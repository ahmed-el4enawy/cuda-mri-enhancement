# Data

## Source
**IXI dataset**: Information eXtraction from Images (Imperial College London), <https://brain-development.org/ixi-dataset/>.
About 600 MR images of normal, healthy subjects acquired at Guy's Hospital, Hammersmith Hospital and the Institute of Psychiatry, London.
Licence: **Creative Commons CC BY-SA 3.0**. Please keep this attribution when redistributing the derived slices.

## What we use
| Item | Value |
|---|---|
| Archive | `IXI-T2.tar` (3.6 GiB), T2-weighted |
| Downloaded | first 3 members only, by **streaming** the tar (`data.download_ixi_subset`), ~20 MB |
| Subjects | IXI002-Guys-0828, IXI012-HH-1211, IXI013-HH-1212 |
| Volume | NIfTI-1 `.nii.gz`, `int16`, 256 × 256 × 112–130, voxel ≈ 0.90–0.94 × 0.90–0.94 × 1.2–1.25 mm, orientation LAS |

The original volumes are stored unchanged in `data/raw/`, which git ignores and the code re-downloads on demand.

## Preprocessing (`data.prepare_ixi_samples`, reproducible)
1. Axial slice at 55 % of the volume height (`slice_index` in each JSON).
2. `np.rot90` for the usual display orientation.
3. Linear map `[0, p99.5] → [0, 255]`, clip above the 99.5th percentile, round to `uint8`.

Output: `data/samples/<subject>_axial<idx>.png` (256 × 256, 8-bit grayscale, 256 levels) plus `.json` with the source file, volume shape and type, voxel size, slice index, raw intensity range and scaling parameters.

## Benchmark sizes
512² to 4096² inputs are **bicubic resamples** of the first 256² slice (`data.resize_uint8`). They change the amount of work only and are never presented as higher-resolution scans.

## Using your own images
Notebook: set `USE_UPLOADED_IMAGES = True`. On Colab a file-upload dialog opens; locally, put files in `data/user/`. PNG/JPG/TIFF and NIfTI are accepted (`data.load_user_image`).
