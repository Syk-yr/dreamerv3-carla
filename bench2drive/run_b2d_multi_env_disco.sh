#!/bin/bash
# Multi-Environment Parallel CARLA 0.9.15 + Centralized Single-GPU DiscoRL Learner (24GB VRAM Budget).
#
# Architecture:
#   - 1 Central GPU Server (`disco_multi_env_server.py`) holds the single World4ScorerDiscoModel
#     and DiscoWorld4ScorerLearner (~2.3 GB VRAM total in bfloat16).
#   - K Parallel `leaderboard_evaluator.py` workers (default K=3 for 24GB GPU).
#   - Each experiment tag (`EXP_TAG`) binds its own config, save_ckpt, logs, and worker results.
#   - Existing route XMLs are preserved across restarts unless `REBUILD_ROUTES=1` is explicitly set,
#     preventing train/dev drift across resumed runs.
#
# Usage:
#   bash bench2drive/run_b2d_multi_env_disco.sh [num_envs=3] [gpu=0] [exp_tag=multi_env] [init_ckpt|-]
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")

NUM_ENVS=${1:-3}
GPU=${2:-0}
EXP_TAG=${3:-${EXP_TAG:-multi_env}}
RAW_CKPT=${4:--}
BASE_PORT=${BASE_PORT:-2000}
BASE_TM_PORT=${BASE_TM_PORT:-8000}
SOCK_PATH=${SOCK_PATH:-/tmp/disco_w4s_${EXP_TAG}_gpu${GPU}.sock}
REBUILD_ROUTES=${REBUILD_ROUTES:-0}
TRAIN_RESUME=${TRAIN_RESUME:-false}
RESUME_WORKERS=${RESUME:-False}

export CARLA_ROOT=${CARLA_ROOT:-/home/syk/CARLA_0.9.15}
export BENCH2DRIVE_ROOT=${BENCH2DRIVE_ROOT:-$REPO}
export PYTHONPATH=$BENCH2DRIVE_ROOT:$BENCH2DRIVE_ROOT/leaderboard:$BENCH2DRIVE_ROOT/scenario_runner:$CARLA_ROOT/PythonAPI/carla:$CARLA_ROOT/PythonAPI:$HERE:$REPO:${PYTHONPATH:-}
export SCENARIO_RUNNER_ROOT=$BENCH2DRIVE_ROOT/scenario_runner
export LEADERBOARD_ROOT=$BENCH2DRIVE_ROOT/leaderboard
export IS_BENCH2DRIVE=True
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

mkdir -p "$HERE/runs/disco_rl/logs_${EXP_TAG}"

# 1. Build route partitions ONLY if missing or explicitly requested via REBUILD_ROUTES=1
NEED_ROUTES=0
if [ "$REBUILD_ROUTES" = "1" ] || [ ! -f "$BENCH2DRIVE_ROOT/leaderboard/data/bench2drive_rl_dev20.xml" ]; then
  NEED_ROUTES=1
else
  for ((i=0; i<NUM_ENVS; i++)); do
    if [ ! -f "$BENCH2DRIVE_ROOT/leaderboard/data/bench2drive_rl_train_env${i}.xml" ]; then
      NEED_ROUTES=1
      break
    fi
  done
fi
if [ "$NEED_ROUTES" = "1" ]; then
  python3 "$HERE/tools/build_rl_train_routes.py" --num-envs "$NUM_ENVS"
else
  echo "[multi-env] Reusing existing deterministic route XMLs (set REBUILD_ROUTES=1 to regenerate)."
fi

# 2. Generate experiment-isolated config JSON binding ckpt, save_ckpt, resume, and route manifest
INIT_CKPT="bench2drive/b2d_agent/weights/w4s_b2d_route_tp_ep14.ckpt"
if [ "$RAW_CKPT" != "-" ]; then
  INIT_CKPT="$RAW_CKPT"
elif [ -n "${CKPT_PATH:-}" ]; then
  INIT_CKPT="$CKPT_PATH"
fi
SAVE_CKPT="${SAVE_CKPT:-bench2drive/runs/disco_rl/w4s_disco_${EXP_TAG}.ckpt}"
EXP_CFG="$HERE/runs/disco_rl/multi_${EXP_TAG}_config.json"
python3 - "$HERE/b2d_agent/disco_config.json" "$EXP_CFG" "$INIT_CKPT" "$SAVE_CKPT" "$TRAIN_RESUME" "$NUM_ENVS" "${WARMUP_STEPS:-}" <<'PYEOF'
import json, sys
base_cfg, out_cfg, init_ckpt, save_ckpt, train_resume, num_envs, warmup_str = sys.argv[1:8]
with open(base_cfg, "r") as f:
    cfg = json.load(f)
cfg["ckpt"] = init_ckpt
cfg["save_ckpt"] = save_ckpt
cfg["resume"] = str(train_resume).lower() in ("true", "1", "yes", "y")
cfg["num_envs"] = int(num_envs)
cfg["routes_manifest"] = "leaderboard/data/bench2drive_rl_manifest.json"
if warmup_str:
    cfg["warmup_steps"] = int(warmup_str)
with open(out_cfg, "w") as f:
    json.dump(cfg, f, indent=2)
PYEOF

PIDS=()
cleanup() {
  echo "[multi-env] Shutting down workers and central learner..."
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  rm -f "$SOCK_PATH"
}
trap cleanup EXIT INT TERM

# 3. Launch Central Single-GPU Inference & DiscoRL Learner Server
SERVER_LOG="$HERE/runs/disco_rl/logs_${EXP_TAG}/central_server.log"
echo "[multi-env] Starting Central DiscoRL-World4Scorer GPU Server ($EXP_TAG) on $SOCK_PATH..."
CUDA_VISIBLE_DEVICES=$GPU python "$HERE/disco_multi_env_server.py" \
  --config "$EXP_CFG" \
  --socket "$SOCK_PATH" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
PIDS+=($SERVER_PID)

for _ in {1..30}; do
  [ -S "$SOCK_PATH" ] && break
  sleep 1
done

# 4. Launch K Leaderboard Evaluator Workers (each spawns its own single CarlaUE4.sh on PORT)
RESUME_ARG=""
if [[ "${RESUME_WORKERS,,}" =~ ^(true|1|yes|y)$ ]]; then
  RESUME_ARG="--resume=True"
fi

cd "$BENCH2DRIVE_ROOT"
WORKER_PIDS=()
for ((i=0; i<NUM_ENVS; i++)); do
  PORT=$((BASE_PORT + i * 10))
  TM_PORT=$((BASE_TM_PORT + i * 10))
  ROUTES_XML="$BENCH2DRIVE_ROOT/leaderboard/data/bench2drive_rl_train_env${i}.xml"
  RES_JSON="$HERE/runs/disco_rl/train_${EXP_TAG}_env${i}_log.json"
  W_LOG="$HERE/runs/disco_rl/logs_${EXP_TAG}/worker_env${i}.log"
  if [ -z "$RESUME_ARG" ] && [ -f "$RES_JSON" ]; then
    rm -f "$RES_JSON"
  fi

  echo "[multi-env] Launching Worker #$i (port=$PORT, tm_port=$TM_PORT, routes=$(basename "$ROUTES_XML"))..."
  DISCO_ENV_ID=$i DISCO_SERVER_SOCK="$SOCK_PATH" \
    python leaderboard/leaderboard/leaderboard_evaluator.py \
    --routes="$ROUTES_XML" --repetitions=1 --track=SENSORS \
    --checkpoint="$RES_JSON" \
    --agent="$HERE/b2d_agent/world4scorer_disco_agent.py" \
    --agent-config="$EXP_CFG" \
    $RESUME_ARG --port="$PORT" --traffic-manager-port="$TM_PORT" --timeout=600 \
    --gpu-rank="$GPU" > "$W_LOG" 2>&1 &
  WPID=$!
  PIDS+=($WPID)
  WORKER_PIDS+=($WPID)
done

echo "[multi-env] All $NUM_ENVS environments launched. Tailing $SERVER_LOG (Ctrl+C to stop)..."
tail -f "$SERVER_LOG" &
TAIL_PID=$!
PIDS+=($TAIL_PID)

wait "${WORKER_PIDS[@]}"
