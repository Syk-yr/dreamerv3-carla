#!/usr/bin/env bash
# EPOCHS=3 bash bench2drive/run_b2d_disco_full.sh [workers] [gpu] [tag] [initial.ckpt|-]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export DISCO_PROFILE=${DISCO_PROFILE:-$HERE/b2d_agent/disco_full.json}
export EPOCHS=${EPOCHS:-3}
export BASE_PORT=${BASE_PORT:-2810} BASE_TM_PORT=${BASE_TM_PORT:-8810}
exec bash "$HERE/run_b2d_multi_env_disco.sh" "${1:-${NUM_ENVS:-4}}" "${2:-${GPU:-0}}" "${3:-${EXP_TAG:-disco_full}}" "${4:--}"
