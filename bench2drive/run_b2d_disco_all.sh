#!/usr/bin/env bash
# Train, select by dev20, evaluate one fixed checkpoint on the official 220.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
N=${1:-${NUM_ENVS:-4}}
GPU=${2:-${GPU:-0}}
TAG=${3:-${EXP_TAG:-disco_full}}
bash "$HERE/run_b2d_disco_full.sh" "$N" "$GPU" "$TAG" "${4:--}"
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi
export RESUME=1 EVAL_SUITE=test220
exec bash "$HERE/run_b2d_disco_220.sh" "$HERE/runs/disco_rl/$TAG/best.ckpt" "${TEST_WORKERS:-$N}" "$GPU" "$TAG"
