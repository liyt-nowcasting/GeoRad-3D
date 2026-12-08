# Installation

Run the code from a Linux shell with an NVIDIA GPU. Python 3.10 and a
CUDA-enabled PyTorch installation are required. The code was developed with
PyTorch `2.5.1+cu118`. The dependency lists below are not a complete lock of that
environment.

## Existing environment

Activate an existing STC-GS-compatible Python environment, then enter the
repository directory. No PyTorch reinstall is needed when that environment already
provides the required packages and CUDA extensions. Install missing Python
dependencies with:

```bash
python -m pip install -r requirements.txt
```

`torchvision` must match the installed PyTorch build. LPIPS uses it for its
AlexNet backbone. For a new environment, install a matching PyTorch/torchvision
pair using the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/)
before installing the requirements above.

## CUDA extensions

Two extension families are required: Mamba and the radar Gaussian rasterizer.
They must be built for the active PyTorch/CUDA environment. Source builds also
require a compatible CUDA toolkit with `nvcc` and a C++ compiler.

### Mamba

Keep the existing `mamba-ssm` and `causal-conv1d` installation if it already runs
the temporal backbone. For an environment where these packages are missing:

```bash
MAMBA_KEEP_CUDA_BUILD=TRUE python -m pip install --no-build-isolation -r requirements_cuda.txt
```

The current [Mamba installation instructions](https://github.com/state-spaces/mamba#installation)
use `MAMBA_KEEP_CUDA_BUILD=TRUE` to include the CUDA selective-scan extension
needed by Mamba-1. The requirements file follows the external dependencies of
[STC-GS](https://github.com/Ziyeeee/STC-GS/blob/main/requirements.txt); newly released
dependency versions have not all been tested with this code.

### Radar rasterizer

The code imports `diff_gaussian_rasterization_radar`. This is the radar-specific
extension from the [STC-GS installation](https://github.com/Ziyeeee/STC-GS#installation).
If it is not already installed, clone its official source into a separate
dependency directory and build it:

```bash
git clone --recursive https://github.com/Ziyeeee/diff-gaussian-rasterization-radar.git ../georad3d_dependencies/diff-gaussian-rasterization-radar
python -m pip install --no-build-isolation ../georad3d_dependencies/diff-gaussian-rasterization-radar
```

The recursive clone includes the renderer's `third_party/glm` dependency. The
renderer is an external dependency and is not bundled in this repository.

## External weights

The following external weight files are used by specific parts of the workflow:

| File | Needed for | How to supply it |
| --- | --- | --- |
| LPIPS-Radar `alexnet.pth` | Test-set perceptual evaluation | Use the radar-specific file from the [STC-GS repository](https://github.com/Ziyeeee/STC-GS/blob/main/alexnet.pth), and set `LPIPS_RADAR_WEIGHTS` to its absolute path. |
| ImageNet AlexNet weights | Standard LPIPS evaluation | The `lpips`/`torchvision` implementation loads its usual cached weights or downloads them when first used. Make these available before evaluation on an offline machine. |
| RAFT `raft-things.pth` | Extracting Gaussian representations from raw radar volumes | Obtain the checkpoint using the [official RAFT download instructions](https://github.com/princeton-vl/RAFT#demos), then pass its path through `mp_represent.py --raft_model`. This is not needed when using existing Gaussian sequences. |

For example, before running test evaluation:

```bash
export LPIPS_RADAR_WEIGHTS=/path/to/external/weights/alexnet.pth
```

See [DATA.md](DATA.md) for the data layout and the main [README](../README.md) for
the ordinary `bash` training and evaluation commands.
