#!/usr/bin/env bash
# Trains one community model.
#
#     ./run_train.sh                          # zymo_d6306, from scratch
#     ./run_train.sh config/zymo_d6331.yaml   # another community
#     RESUME=checkpoints/zymo_d6306/nanomixformer-zymo_d6306-k8-last.pt ./run_train.sh
#
# Outputs, with <run> read from run_name in the config:
#     checkpoints/<run>/                      nanomixformer-<run>-k<K>-{best,last}.pt
#     results/<run>/training/metrics/         training_log.csv
#     results/<run>/training/figures/         latent projections
set -euo pipefail
cd "$(dirname "$0")"

CONFIG="${1:-config/zymo_d6306.yaml}"
RESUME="${RESUME:-}"

[ -f "$CONFIG" ] || { echo "Config not found: $CONFIG" >&2; exit 1; }

export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

ARGS=(--config "$CONFIG")
if [ -n "$RESUME" ]; then
    [ -f "$RESUME" ] || { echo "Checkpoint not found: $RESUME" >&2; exit 1; }
    ARGS+=(--resume "$RESUME")
fi

echo "Training | config=$CONFIG"
python src/run.py "${ARGS[@]}"
