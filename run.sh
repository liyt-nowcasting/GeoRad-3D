#!/usr/bin/env bash
set -euo pipefail

GEORAD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${GEORAD_CONFIG:-}" ]]; then
    source "$GEORAD_CONFIG"
fi
cd "$GEORAD_ROOT"
PYTHON_BIN="${GEORAD_PYTHON:-python}"

usage() {
    cat <<'HELP'
Usage: bash run.sh {train|test|smoke} [variant] [extra Python arguments]

Variants:
  georad3d        Complete method (default); initialize from a Hybrid checkpoint.
  hybrid         Parcel-wise transport + learned radiometry base + residual CFM.
  radiometry_cfm Parcel-wise transport + radiometry CFM around persistence.
  full_state_cfm Parcel-wise transport + full-state CFM around the base state.

Required environment:
  GAUSSIANS_DIR  Directory of Gaussian sequences, statistics.npz, sorted_indices.hdf5.
  SPLIT_JSON     Existing train/val/test split JSON.
  RADAR_HDF5    Raw radar HDF5 (test only).
  LPIPS_RADAR_WEIGHTS  External radar AlexNet weights (test only).

Optional environment:
  GEORAD_CONFIG Shell file containing your path settings.
  GEORAD_PYTHON Python executable in the installed environment (default: python).
  OUTPUT_ROOT   Output parent (default: ./outputs).
  RUN_DIR       Training output directory (default: OUTPUT_ROOT/variant).
  TEST_DIR      Evaluation output directory (default: RUN_DIR/evaluation).
  INIT_CKPT     Weights for initialization; georad3d defaults to Hybrid last.ckpt.
  CKPT_PATH     Evaluation checkpoint (default: RUN_DIR/checkpoints/last.ckpt).
  DEVICES       Visible GPUs used for training (default: 1; paper training: 4).
  BATCH_SIZE    Per-device training batch size (default: 1).
  NUM_WORKERS   Training workers (default: 4).
  MAX_EPOCHS    Training epochs (default: 50).
  PRECISION     Training precision (default: 16-mixed).
  DRY_RUN       Set to 1 to print the command without running Python.

smoke runs one training batch and one validation batch, with no checkpoint
required. It checks execution; it does not reproduce a trained forecast.
No scheduler is invoked and CUDA_VISIBLE_DEVICES is left to your environment.
HELP
}

if [[ $# -eq 0 || "$1" == "--help" || "$1" == "-h" ]]; then
    usage
    exit 0
fi
action="$1"
shift
case "$action" in
    train|test|smoke) ;;
    *) printf 'Unknown action: %s\n' "$action" >&2; usage >&2; exit 2 ;;
esac
variant="georad3d"
if [[ $# -gt 0 && "$1" != --* ]]; then
    variant="$1"
    shift
fi
case "$variant" in
    georad3d|hybrid|radiometry_cfm|full_state_cfm) ;;
    *) printf 'Unknown variant: %s\n' "$variant" >&2; usage >&2; exit 2 ;;
esac
if [[ $# -eq 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
    usage
    exit 0
fi

require_var() {
    local key="$1"
    if [[ -z "${!key:-}" ]]; then
        printf 'Set %s before running this command. See configs/paths.example.sh.\n' "$key" >&2
        exit 2
    fi
}
require_var GAUSSIANS_DIR
require_var SPLIT_JSON
OUTPUT_ROOT="${OUTPUT_ROOT:-$GEORAD_ROOT/outputs}"
RUN_DIR="${RUN_DIR:-$OUTPUT_ROOT/$variant}"

common_args=(
    --model_variant "$variant"
    --dataset_dir "$GAUSSIANS_DIR"
    --json_path "$SPLIT_JSON"
    --d_model 192 --n_layer 32 --lr 5e-4
    --value_scale 70
    --cfm_sigma 0.15 --cfm_solver_steps 8 --flow_token_chunk_size 16384
    --summary_method quantile --summary_quantile 0.80
    --summary_blend_alpha 0.65 --summary_anchor base
    --geometry_loss_weight 1.0 --radiometry_loss_weight 1.0
    --cfm_loss_weight 0.75 --smooth_loss_weight 0.05
    --render_loss_weight 0.0 --proj_loss_weight 0.0
    --intensity_weight_alpha 2.0 --intensity_weight_beta 1.5 --intensity_weight_clamp 6.0
    --transport_basis_dim 4 --transport_basis_type poly3
    --transport_residual_weight 0.15 --transport_field_smooth_weight 0.02
    --transport_residual_reg_weight 0.01 --transport_field_xyz_loss_weight 0.0
    --transport_center_mode mean
)

if [[ "$action" == "test" ]]; then
    require_var RADAR_HDF5
    require_var LPIPS_RADAR_WEIGHTS
    checkpoint="${CKPT_PATH:-$RUN_DIR/checkpoints/last.ckpt}"
    command=("$PYTHON_BIN" -u test.py "${common_args[@]}"
        --devices 1 --batch_size 1 --num_workers 0 --precision 32
        --hdf_path "$RADAR_HDF5" --ckpt_path "$checkpoint"
        --save_dir "${TEST_DIR:-$RUN_DIR/evaluation}"
        --eval_num_samples 6
        --loader_pin_memory off --loader_persistent_workers off --loader_prefetch_factor 1)
    export LPIPS_RADAR_WEIGHTS
else
    command=("$PYTHON_BIN" -u train.py "${common_args[@]}"
        --devices "${DEVICES:-1}" --batch_size "${BATCH_SIZE:-1}"
        --num_workers "${NUM_WORKERS:-4}" --precision "${PRECISION:-16-mixed}"
        --max_epochs "${MAX_EPOCHS:-50}" --save_dir "$RUN_DIR"
        --eval_num_samples 4)
    init_checkpoint="${INIT_CKPT:-}"
    if [[ "$variant" == "georad3d" && -z "$init_checkpoint" ]]; then
        candidate="$OUTPUT_ROOT/hybrid/checkpoints/last.ckpt"
        if [[ -f "$candidate" || ( "${DRY_RUN:-0}" == "1" && "$action" == "train" ) ]]; then
            init_checkpoint="$candidate"
        elif [[ "$action" == "train" ]]; then
            printf 'The paper training recipe initializes georad3d from Hybrid.\n' >&2
            printf 'First run: bash run.sh train hybrid\n' >&2
            printf 'Or set INIT_CKPT to your existing Hybrid checkpoint.\n' >&2
            printf 'For a one-batch execution check, run: bash run.sh smoke georad3d\n' >&2
            exit 2
        fi
    fi
    if [[ -n "$init_checkpoint" ]]; then
        command+=(--init_ckpt "$init_checkpoint")
    fi
    if [[ "$action" == "smoke" ]]; then
        command+=(--fast_dev_run 1 --num_workers 0 --save_dir "$OUTPUT_ROOT/smoke/$variant")
    fi
fi
command+=("$@")
printf 'Running:'
printf ' %q' "${command[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
exec "${command[@]}"
