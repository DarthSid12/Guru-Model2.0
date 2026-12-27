import torch
import torch.nn.functional as F
import torchvision.transforms as T
import numpy as np

from typing import Callable

class RadialMapping(torch.nn.Module):
    """
    A radial mapping takes three parameters: M_p, M_e, and M_f.
    M_p is the radial sampling param, M_e the tangential sampling param,
    and M_f is the parameter Kseniia was discussing, with pixel averaging in a circle around the sampled point.

    They are functions - at eccentricity E, we have cortical distance accumulation of
    S_p(E) = integral from 0 to E of M_p(e) de;

    and at eccentricity E, the tangential distance P between sampling points follows 
    ds_e/dP = M_e(E);

    and finally, M_f(E) tells us the radius of the pixel averaging circle at eccentricity E.

    With these parameters, plugging in the right values can implement any reasonable radial mapping,
    including Log Polar, Cotrell Hanson - or pretty much whatever the heck we want.
    """
    def __init__(self,
        M_p: Callable[[float], float],
        M_e: Callable[[float], float],
        M_f: Callable[[float], float] = lambda r: 1.0, 

        # distance from viewer to image - important as E = sin(R/D)
        D: int = 224 * 5,

        # how large the transformed images will be
        width: int = 224,
        height: int = 224
    ):
        super().__init__()

        """
        Standard biological measurements use eccentricity E;
        is much easier to create images using R, so we convert:
        the self.func params are in terms of R.
        """
        self.M_p = lambda r: M_p(np.sin(r/D))
        self.M_e = lambda r: M_e(np.sin(r/D))
        self.M_f = lambda r: M_f(np.sin(r/D))

        self.width = width
        self.height = height


    # ==================================================
    # PICKING THE GEOMETRY GIVEN M_e, M_p, M_f
    # ==================================================


    def pick_radii(self, R_max: int, num_r: int, resolution: int = 10000) -> np.ndarray:
        """
        Returns a list of circle radii (will be taken around the fovea of the image)
        """

        # Sample the eccentricity interval
        R = np.linspace(0, R_max, resolution)

        # Evaluate radial magnification
        Mp = np.array([self.M_p(r) for r in R])

        # Numerically integrate M_p using the trapezoidal rule
        S_p = np.zeros_like(R)
        S_p[1:] = np.cumsum(
            (Mp[:-1] + Mp[1:]) * np.diff(R) / 2
        )

        # Choose equally spaced positions in cumulative magnification
        targets = np.linspace(0, S_p[-1], num_r)

        # Invert S_p(R) through interpolation
        radii = np.interp(targets, S_p, R)

        return radii


    def pick_angles(self, radii: np.ndarray, norm_amount: int = 1, min_angles: int = 4) -> list[np.ndarray]:
        """
        Picks the angles at which we sample points for each circle

        norm_amount is to normalize how many angles we want for circumference from 0 to 1;

        min angles is because I don't want there to be absolutely no sampled points ...
        the choice of 4 is completely "it looks nice", so subject to alteration
        """

        angles = []
        for R in radii:
            circumference = 2 * np.pi * R * self.M_e(R)
            num_angles = int(max(min_angles, norm_amount * np.ceil(circumference)))
            theta = np.linspace(0, 2 * np.pi, num_angles, endpoint=False)
            angles.append(theta)

        return angles


    def pick_pooling_sizes(self, radii: np.ndarray, base_radius: float = 1.0) -> np.ndarray:
        return np.array([base_radius * self.M_f(R) for R in radii])


    # ==================================================
    # INDIVIDUAL PIXEL AND COLUMN VALUES
    # ==================================================


    def pool_circle(
        self,
        image: torch.Tensor,
        R: float,
        theta: np.ndarray,
        pool_radius: float,
        center_x: float,
        center_y: float
    ) -> torch.Tensor:
        """
        Samples all angular points on one circle and averages
        the pixels inside each point's circular pooling neighborhood.

        Input image: (B, C, H, W)
        Returns:     (B, C, num_angles)
        """

        B, C, H, W = image.shape
        device = image.device
        dtype = image.dtype

        if pool_radius < 0:
            raise ValueError("Pooling radius cannot be negative")

        # Angular sampling coordinates
        theta = torch.as_tensor(theta, device=device, dtype=dtype)

        x = center_x + R * torch.cos(theta)
        y = center_y - R * torch.sin(theta)

        # Construct a square grid containing the pooling circle
        radius = int(np.ceil(pool_radius))

        offsets = torch.arange(-radius, radius + 1, device=device, dtype=dtype)

        dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")

        # Keep only offsets inside the circular neighborhood
        valid = (dx**2 + dy**2) <= pool_radius**2

        dx = dx[valid]
        dy = dy[valid]

        K = len(dx)
        A = len(theta)

        # Coordinates of every pixel to be averaged:
        # (A, K)
        sample_x = x[:, None] + dx[None, :]
        sample_y = y[:, None] + dy[None, :]

        # Normalize coordinates for grid_sample
        if W > 1:
            norm_x = 2 * sample_x / (W - 1) - 1
        else:
            norm_x = torch.zeros_like(sample_x)

        if H > 1:
            norm_y = 2 * sample_y / (H - 1) - 1
        else:
            norm_y = torch.zeros_like(sample_y)

        grid = torch.stack((norm_x, norm_y), dim=-1)

        # grid_sample expects (B, H_out, W_out, 2)
        grid = grid.reshape(1, A * K, 1, 2)
        grid = grid.expand(B, -1, -1, -1)

        # Border replication matches the old implementation's
        # coordinate clamping behavior.
        sampled = F.grid_sample(
            image,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True
        )

        # (B, C, A, K)
        sampled = sampled.reshape(B, C, A, K)

        # Average the circular neighborhoods
        return sampled.mean(dim=-1)


    def interpolate_angles(
        self,
        samples: torch.Tensor
    ) -> torch.Tensor:
        """
        Periodically interpolates angular samples to self.height to get nice 2D image

        Input:  (B, C, num_angles)
        Output: (B, C, height)
        """

        A = samples.shape[-1]

        # Target angular positions, expressed in sample-index units
        positions = (
            torch.arange(
                self.height,
                device=samples.device,
                dtype=samples.dtype
            ) * A / self.height
        )

        idx0 = positions.floor().long()
        idx1 = (idx0 + 1) % A

        fraction = (positions - idx0).view(1, 1, -1)

        first = samples.index_select(-1, idx0)
        second = samples.index_select(-1, idx1)

        return first * (1 - fraction) + second * fraction


    # ==================================================
    # FINAL IMAGE FORWARDING
    # ==================================================


    def forward(self, old_image, center_x=None, center_y=None):
        H, W = old_image.shape[-2:]
        R_max = min(H, W) / 2

        # Generate sampling geometry
        radii = self.pick_radii(R_max, self.width)
        angles = self.pick_angles(radii)
        pooling_sizes = self.pick_pooling_sizes(radii)

        return self.new_image(
            old_image,
            center_x,
            center_y,
            radii,
            angles,
            pooling_sizes
        )


    def new_image(
        self,
        old_image: torch.Tensor,
        center_x=None,
        center_y=None,
        radii=None,
        angles=None,
        pooling_sizes=None
    ) -> torch.Tensor:
        """
        Transforms an image using the previously calculated
        eccentricities, angles, and pooling sizes.

        Accepts:
            (C, H, W)
            (B, C, H, W)

        Returns:
            (C, height, width)
            (B, C, height, width)
        """

        # Allow both individual images and batches
        single_image = old_image.ndim == 3

        if single_image:
            old_image = old_image.unsqueeze(0)

        if old_image.ndim != 4:
            raise ValueError("Expected image shape (C,H,W) or (B,C,H,W)")

        B, C, H, W = old_image.shape

        # Default center is the image center
        if center_x is None:
            center_x = (W - 1) / 2

        if center_y is None:
            center_y = (H - 1) / 2

        if radii is None or angles is None or pooling_sizes is None:
            raise ValueError("Sampling geometry must be provided")

        # grid_sample requires floating-point input
        image = old_image.float()

        columns = []

        for R, theta, pool_radius in zip(radii, angles, pooling_sizes):
            # Sample and pool around every angular position
            samples = self.pool_circle(
                image,
                float(R),
                theta,
                float(pool_radius),
                center_x,
                center_y
            )

            # Make this circle's samples into one output column
            column = self.interpolate_angles(samples)

            columns.append(column)

        # Each column: (B, C, height)
        # Combined:    (B, C, height, width)
        result_image = torch.stack(columns, dim=-1)

        if single_image:
            result_image = result_image.squeeze(0)

        return result_image

