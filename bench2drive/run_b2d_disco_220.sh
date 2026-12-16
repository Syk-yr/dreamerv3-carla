#!/usr/bin/env bash
# bash bench2drive/run_b2d_disco_220.sh [model.ckpt] [workers] [gpu] [output_tag]
# EVAL_SUITE=dev20 uses a separate output directory and never promotes a model.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/disco_env.sh"
cd "$BENCH2DRIVE_ROOT"
export RESUME=${RESUME:-1}
exec python -u "$HERE/disco_eval.py" \
  "${1:-$HERE/runs/disco_rl/disco_full/best.ckpt}" "${2:-${NUM_ENVS:-4}}" \
  "${3:-${GPU:-0}}" "${4:-${EXP_TAG:-disco_full}}" --suite "${EVAL_SUITE:-test220}"
