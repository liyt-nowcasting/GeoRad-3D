# Copy to paths.local.sh, replace the example paths, then:
#   source paths.local.sh
# Or: GEORAD_CONFIG=/absolute/path/to/paths.local.sh bash run.sh smoke georad3d
# Prepare data with STC-GS: https://github.com/Ziyeeee/STC-GS#dataset-extraction
# The split JSON and all generated data remain outside this repository.
export GAUSSIANS_DIR="/path/to/stcgs_prepared/gaussians"
export SPLIT_JSON="/path/to/stcgs_prepared/radar.json"
export RADAR_HDF5="/path/to/stcgs_prepared/radar.hdf5"
export LPIPS_RADAR_WEIGHTS="/path/to/alexnet.pth"
export OUTPUT_ROOT="/path/to/outputs/georad3d"

# Optional: reuse an already trained Hybrid checkpoint for the complete method.
# export INIT_CKPT="/path/to/hybrid/checkpoints/last.ckpt"

# Optional: evaluate an existing final checkpoint without retraining.
# export CKPT_PATH="/path/to/georad3d/checkpoints/last.ckpt"

# Use the Python executable of your existing GPU environment.
# export GEORAD_PYTHON="/path/to/environment/bin/python"
# export DEVICES=1
