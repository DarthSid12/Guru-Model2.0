# Dataset sources and saved URLs

The original URLs were saved in local download and curation records. The recovered
records are now in [`execution/sources/`](../execution/sources/), indexed by
[`CATALOG.json`](../execution/sources/CATALOG.json). These are source provenance;
they are not hosted copies of our prepared image banks.

## Training datasets

| Bank | Source we used | Saved records |
|---|---|---|
| Faces: 2,048 identities, 200/12/12 train/valid/test photos each | [ProgramComputer/VGGFace2 on Hugging Face](https://huggingface.co/datasets/ProgramComputer/VGGFace2), pinned revision `e88b15e7e87936910b79ba4986132249467ee9d9` | [Archive and metadata URLs, selection seed and identity-order pointer](../execution/sources/faces_vgg2k.json) |
| Objects: 64 categories, 500/100/100 photos each | Open Images photographs, downloaded from its S3 mirror or the recorded Flickr URL | [All 44,800 selected photo records](../execution/sources/objects_wordbank64.json.gz), with source URL, class, split, source/PNG/pixel hashes, crop, rotation, author and license metadata where recorded |
| Houses: 128 selected identities | [Houses dataset](https://github.com/emanhamed/Houses-dataset), exterior originals plus our AI-generated views | [All 128 selected original URLs and hashes](../execution/sources/houses128_originals.json) |

### Faces

The pinned source contains the full archive and metadata, not our selected,
pre-split VGG2k bank. Preserve the final 2,048-identity order and the recorded
`n000003` → `n000008` replacement. Selection seed is 20260923; it is separate
from model training seeds. The original archive SHA-256 was not recorded.

On December 2, 2026, unauthenticated requests to the pinned train archive and
train-list URLs returned HTTP 401. These are the URLs from our original download,
but availability now requires working authorized access. Do not silently replace
this source with the old 128-face Google Drive archive.

### Objects

The compressed JSON contains exactly 32,000 training, 6,400 validation and 6,400
test photo records. It preserves the selected URLs rather than repeating a new
random search. It was recovered from the training registration's
`SOURCE_PHOTO_PROVENANCE.json`, byte-identical to the curation `PHOTO_SPLITS.json`
(SHA-256 `01a1c077b6dea1f532b692239db3f2607a36c7008860468b4b534df80aaaa88b`).
Local absolute file paths were omitted; public source and attribution metadata
were retained. Read it with:

```python
import gzip, json
with gzip.open("execution/sources/objects_wordbank64.json.gz", "rt") as source:
    records = json.load(source)
first_photo = records["images"][0]
print(first_photo["class_name"], first_photo["split"], first_photo["url"])
```

The source JPEG is different from the normalized training PNG. Reconstruction
must preserve the saved crop, EXIF/metadata policy, 224 × 224 bicubic padding
with gray `(127,127,127)`, and recorded rotation, then verify the pixel hash.
Historical normalization code is preserved in
[`fetch_photos.py`](../handoff/snapshots/wordbank-inanimate-20261105/fetch_photos.py).
These provenance records must **not** be passed directly to the generic download
manifest provider: it copies bytes and does not perform those transformations.
A successful sample URL check does not establish availability of all 44,800 URLs;
third-party photos may disappear. Preserve the saved bank for exact replay.

### Houses

The 128 URLs are original reference photographs, not all synthetic views. The
saved URLs use the upstream `master` branch; verify the recorded hashes before
reuse. A sample exterior URL returned an image on December 2, 2026.

The earlier three-view training recipe uses original/left15/right15 for training,
left30 for validation and right30 as the test source (inverted during evaluation).
The later eight-view recipe adds five saved random synthetic views to training;
it retains the same held-out views. Generating new pictures from the originals
would not recreate the saved training data.

There is currently **no public download URL recorded for our generated views or
complete prepared house bank**. Their original manifests and receipts live in the
workspace under `output/manual-houses128-20261027/` and
`output/manual-houses128-random5-20261030/`. The saved generated assets must be
transferred separately; the source photographs alone are insufficient.

## Evaluation sources

* **Kanwisher Set A:** [authors' OSF project](https://osf.io/dbks3/).
  [Saved manifest](../execution/sources/kanwisher_setA.json) contains all 200
  original upright image URLs and hashes (40 identities × five photographs).
* **Yin houses:** [DalHouses](https://figshare.com/articles/dataset/DalHouses/1279430).
  [Saved upstream collection listing](../execution/sources/dalhouses_collection.json)
  includes per-file download URLs and MD5 values. This is the whole upstream
  listing, not our selected/corrected 64-image bank. Preserve that bank's selection,
  rotations and coordinates; its packing receipt is
  [PACKED_HOUSES.json](../handoff/snapshots/sdsc-yin-no-generic-s46-20261111/completed-sdsc/PACKED_HOUSES.json).
* **Yin faces:** the authorized CFD white-male neutral 64-image bank is a separate
  asset. No original public direct-download URL was recovered in this catalog.
* **Yin objects:** the separate fixed 64-image evaluation bank is not the
  44,800-photo training manifest. Do not replace it by sampling these records.

## Using the downloader

[`execution/configs/download.json`](../execution/configs/download.json) continues
to import the exact prepared training banks from `data/assets/`. Replace a source
entry with an authorized prepared-bank archive or a correctly pre-split image
manifest when one is available. The upstream archives/catalogs above do not
satisfy those imports automatically. See the
[download instructions](../execution/README.md#1-downloadimport).

The older Google Drive 128-face and ImageNet1k links in the legacy downloader are
for different datasets. They do not restore the current training diet. No image
banks, model weights, access tokens or passwords are included in this catalog.
