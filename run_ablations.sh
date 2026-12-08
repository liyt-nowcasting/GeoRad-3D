#!/usr/bin/env bash
set -euo pipefail
GEORAD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${GEORAD_CONFIG:-}" ]]; then
    source "$GEORAD_CONFIG"
    unset GEORAD_CONFIG
fi
action="${1:-both}"
case "$action" in
    train|test|both) ;;
    -h|--help)
        printf 'Usage: bash run_ablations.sh [train|test|both]\n'
        printf 'Runs full_state_cfm, radiometry_cfm, and hybrid sequentially.\n'
        printf 'Uses the same environment variables as run.sh.\n'
        exit 0 ;;
    *) printf 'Choose train, test, or both.\n' >&2; exit 2 ;;
esac
# Each ablation starts from scratch and uses its own output/checkpoint directory.
unset INIT_CKPT CKPT_PATH RUN_DIR TEST_DIR
for variant in full_state_cfm radiometry_cfm hybrid; do
    if [[ "$action" == "train" || "$action" == "both" ]]; then
        bash "$GEORAD_ROOT/run.sh" train "$variant"
    fi
    if [[ "$action" == "test" || "$action" == "both" ]]; then
        bash "$GEORAD_ROOT/run.sh" test "$variant"
    fi
done
