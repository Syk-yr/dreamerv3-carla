#!/usr/bin/env bash
# A two-worker closed-loop check, followed by two held-out routes. Never promotes best.ckpt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export DISCO_SMOKE=1 EPOCHS=1 WARMUP_STEPS=0 EVAL_EVERY_EPOCHS=1
exec bash "$HERE/run_b2d_multi_env_disco.sh" 2 "${1:-0}" "${2:-smoke_$(date +%Y%m%d_%H%M%S)}" "${3:--}"
