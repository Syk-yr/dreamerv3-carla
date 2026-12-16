#!/usr/bin/env bash
# Usage: EPOCHS=3 bash bench2drive/run_b2d_multi_env_disco.sh [envs] [gpu] [tag] [initial.ckpt|-]
# The trainer persists across epochs. Each epoch gets fresh balanced XMLs and its own logs.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/disco_env.sh"
cd "$BENCH2DRIVE_ROOT"
exec python -u "$HERE/disco_runner.py" "${1:-${NUM_ENVS:-3}}" "${2:-${GPU:-0}}" "${3:-${EXP_TAG:-multi_env}}" "${4:--}"
