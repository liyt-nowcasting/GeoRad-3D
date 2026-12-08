# Data preparation and interface

GEORAD-3D uses the radar data preparation and temporally coherent Gaussian
representation of [STC-GS](https://github.com/Ziyeeee/STC-GS). Obtain the public
data from the [3D-NEXRAD dataset linked by STC-GS](https://huggingface.co/datasets/Ziyeeee/3D-NEXRAD)
and follow the upstream instructions to prepare the forecasting inputs.

This repository contains code only. Raw radar data, dataset split manifests
(`.json`), Gaussian sequence files, sorting indices, and normalization statistics
are external inputs prepared with the steps below.

## Prepare data in the STC-GS repository

Use the upstream [Dataset Extraction](https://github.com/Ziyeeee/STC-GS#dataset-extraction)
and [Running](https://github.com/Ziyeeee/STC-GS#running) sections for the preparation
procedure:

1. Obtain and extract the selected public radar data.
2. Run the upstream preprocessing step to construct the sequence split JSON.
3. Run the upstream re-representation step to extract Gaussian sequences.
4. Run the upstream sorting/statistics step to prepare the forecasting inputs.

Perform these steps in the STC-GS repository using its installation and external
weight instructions. Then point GEORAD-3D to the prepared outputs:

```bash
export RADAR_HDF5="/path/to/stcgs_prepared/radar.hdf5"
export SPLIT_JSON="/path/to/stcgs_prepared/radar.json"
export GAUSSIANS_DIR="/path/to/stcgs_prepared/gaussians"
```

Replace these example paths with the actual outputs. No experiment-specific JSON
filename is hard-coded into GEORAD-3D. If the data are already prepared, reuse
the existing files. Complete the remaining path settings using
[paths.example.sh](../configs/paths.example.sh).

## Forecasting inputs

Training uses a Gaussian directory and a split JSON. Evaluation additionally
uses the corresponding raw radar HDF5 file. The default configuration has five
input frames and twenty future frames, with 512 by 512 horizontal resolution
and 36 rendered height levels.

| Input | Required contents |
| --- | --- |
| `--dataset_dir` / `GAUSSIANS_DIR` | Gaussian sequence HDF5 files, `sorted_indices.hdf5`, and `statistics.npz`. |
| `--json_path` / `SPLIT_JSON` | An external JSON object with `train`, `val`, and `test` keys. Each value is a list of sequences; each sequence is an ordered list of 25 raw-HDF5 group names. |
| `--hdf_path` / `RADAR_HDF5` | The matching raw radar HDF5 file for rendered evaluation. It is also used when training explicitly enables rendered supervision or rendered validation metrics. |

### Gaussian files

The loader forms a sequence ID from the first and last frame timestamps. For
example, `nexrad_3d_v4_2_20220305T180000Z` is shortened to `202203051800`.
A sequence from 18:00 to 20:00 is therefore stored as
`sequence_202203051800-202203052000.hdf5`. These names illustrate the file format;
no such data files are stored in this repository.

Each sequence file contains datasets `seq_00` through `seq_24`. Each dataset is
an `N x 16` array with the same parcel indexing across all 25 frames:

| Zero-based columns | Stored attributes |
| --- | --- |
| `0:3` | Parcel center: x, y, z. |
| `3:9` | Six radiometric coefficients: Z_H, SW, AzShr, Div, Z_DR, K_DP. |
| `9:12` | Three scale attributes. |
| `12:16` | Four rotation-quaternion attributes. |

`sorted_indices.hdf5` contains one integer permutation per sequence, keyed by
`<start>-<end>`, for example `202203051800-202203052000`. The same permutation is
applied to every frame in that sequence.

`statistics.npz` contains the four 16-element arrays `mean`, `std`,
`delta_mean`, and `delta_std`, consumed by `datasets/stcgs_dataset.py`.
The inherited `utils/sort_stat.py` computes statistics from the training split
with its original normalization convention and generates sorting indices for
all three splits. Keep these files together with the Gaussian sequences and
split used to produce them.

### Raw radar HDF5

Each frame name in the split JSON must be a group in the raw HDF5 file. Each
group contains six arrays named `Z_H`, `SW`, `AzShr`, `Div`, `Z_DR`, and `K_DP`,
with shape `[height, y, x]`. The inherited loader drops the first two height
levels, applies channel scales `[70, 20, 0.02, 0.02, 20, 50]`, and interpolates
the remaining 27 height levels to the 36-level forecast grid. These operations
are implemented in `datasets/stcgs_dataset.py`; provide the original radar
products rather than applying them again before loading.

## Included preparation utilities

`utils/preprocess.py`, `mp_represent.py`, and `utils/sort_stat.py` are inherited
source utilities, not dataset files. The upstream STC-GS instructions above are
the primary data preparation guide. The local extraction entry point also
accepts an explicit `--json_path` and an external `--raft_model`; see
[INSTALL.md](INSTALL.md) for the external RAFT weights. Keep generated data
outside the repository.

## Keep a fixed split for an experiment

Use the same split JSON, Gaussian sequences, and normalization statistics for
all variants in a comparison. The included preprocessing helper uses
`random.shuffle` without setting a seed, so running split generation again can
change sequence membership. Retain the chosen split once prepared.

Exact numerical reproduction of a reported result requires the corresponding
split and prepared inputs. This repository does not redistribute split
manifests; a split regenerated from the public data can give slightly different
numbers.
