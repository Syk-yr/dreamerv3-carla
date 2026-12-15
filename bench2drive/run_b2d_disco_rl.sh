#!/bin/bash
# Closed-loop DiscoRL meta-learning fine-tuning & evaluation for World4Scorer on Bench2Drive.
#
# Usage:
#   1. Verify original baseline evaluation capability on bench2drive220.xml (unchanged 73.27 DS agent):
#      bash bench2drive/run_b2d_disco_rl.sh eval_orig [routes_xml|-] [route_id|-] [gpu] [unused|-] [exp_tag]
#      (e.g. single-route smoke test: bash bench2drive/run_b2d_disco_rl.sh eval_orig - 1711 0 - baseline_smoke)
#
#   2. Run single-env closed-loop DiscoRL fine-tuning with isolated ckpt, save_ckpt, config, and logs per exp_tag:
#      bash bench2drive/run_b2d_disco_rl.sh train [routes_xml|-] [route_id|-] [gpu] [init_ckpt|-] [exp_tag]
#      (e.g. Path A only: WARMUP_STEPS=999999 bash bench2drive/run_b2d_disco_rl.sh train - - 0 - pathA_only)
#      (e.g. Path A+B:    WARMUP_STEPS=200    bash bench2drive/run_b2d_disco_rl.sh train - - 0 - pathA_plus_B)
#
#   3. Evaluate on geographically isolated dev set bench2drive_rl_dev20.xml (isolated per exp_tag):
#      bash bench2drive/run_b2d_disco_rl.sh eval_dev [routes_xml|-] [route_id|-] [gpu] [ckpt_path|-] [exp_tag]
#      (e.g. bash bench2drive/run_b2d_disco_rl.sh eval_dev - - 0 bench2drive/runs/disco_rl/w4s_disco_pathA_plus_B.ckpt pathA_plus_B)
#
#   4. Evaluate fine-tuned checkpoint on official bench2drive220.xml with original World4ScorerAgent:
#      bash bench2drive/run_b2d_disco_rl.sh eval_disco [routes_xml|-] [route_id|-] [gpu] [ckpt_path|-] [exp_tag]
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")

export CARLA_ROOT=${CARLA_ROOT:-/home/syk/CARLA_0.9.15}
export BENCH2DRIVE_ROOT=${BENCH2DRIVE_ROOT:-$REPO}

MODE=${1:-train}
if [ "$MODE" = "train" ]; then
  DEFAULT_ROUTES="$BENCH2DRIVE_ROOT/leaderboard/data/bench2drive_rl_train.xml"
  [ -f "$DEFAULT_ROUTES" ] || python3 "$HERE/tools/build_rl_train_routes.py"
elif [ "$MODE" = "eval_dev" ]; then
  DEFAULT_ROUTES="$BENCH2DRIVE_ROOT/leaderboard/data/bench2drive_rl_dev20.xml"
  [ -f "$DEFAULT_ROUTES" ] || python3 "$HERE/tools/build_rl_train_routes.py"
else
  DEFAULT_ROUTES="$BENCH2DRIVE_ROOT/leaderboard/data/bench2drive220.xml"
fi

RAW_ROUTES=${2:--}
if [ "$RAW_ROUTES" = "-" ]; then
  ROUTES="$DEFAULT_ROUTES"
else
  ROUTES="$RAW_ROUTES"
fi
SUBSET=${3:--}
GPU=${4:-0}
RAW_CKPT=${5:--}
EXP_TAG=${6:-${EXP_TAG:-latest}}

# Put $BENCH2DRIVE_ROOT before $BENCH2DRIVE_ROOT/scenario_runner so both `import srunner`
# and `import scenario_runner.srunner` resolve cleanly without being shadowed by scenario_runner.py.
export PYTHONPATH=$BENCH2DRIVE_ROOT:$BENCH2DRIVE_ROOT/leaderboard:$BENCH2DRIVE_ROOT/scenario_runner:$CARLA_ROOT/PythonAPI/carla:$CARLA_ROOT/PythonAPI:$HERE:$REPO:${PYTHONPATH:-}
export SCENARIO_RUNNER_ROOT=$BENCH2DRIVE_ROOT/scenario_runner
export LEADERBOARD_ROOT=$BENCH2DRIVE_ROOT/leaderboard
export IS_BENCH2DRIVE=True
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

SUBARG=""
[ "$SUBSET" != "-" ] && SUBARG="--routes-subset=$SUBSET"

mkdir -p "$HERE/runs/disco_rl"

if [ "$MODE" = "eval_orig" ]; then
  AGENT="$HERE/b2d_agent/world4scorer_agent.py"
  CFG="$HERE/b2d_agent/config.json"
  RESULT="$HERE/runs/disco_rl/eval_orig_${EXP_TAG}_results.json"
  RESUME_EVAL=${RESUME:-False}
elif [ "$MODE" = "train" ]; then
  AGENT="$HERE/b2d_agent/world4scorer_disco_agent.py"
  INIT_CKPT="bench2drive/b2d_agent/weights/w4s_b2d_route_tp_ep14.ckpt"
  if [ "$RAW_CKPT" != "-" ]; then
    INIT_CKPT="$RAW_CKPT"
  elif [ -n "${CKPT_PATH:-}" ]; then
    INIT_CKPT="$CKPT_PATH"
  fi
  SAVE_CKPT="${SAVE_CKPT:-bench2drive/runs/disco_rl/w4s_disco_${EXP_TAG}.ckpt}"
  TRAIN_RESUME="${TRAIN_RESUME:-false}"
  CFG="$HERE/runs/disco_rl/train_${EXP_TAG}_config.json"
  python3 - "$HERE/b2d_agent/disco_config.json" "$CFG" "$INIT_CKPT" "$SAVE_CKPT" "$TRAIN_RESUME" "$ROUTES" "${WARMUP_STEPS:-}" <<'PYEOF'
import json, sys
base_cfg, out_cfg, init_ckpt, save_ckpt, train_resume, routes_xml, warmup_str = sys.argv[1:8]
with open(base_cfg, "r") as f:
    cfg = json.load(f)
cfg["ckpt"] = init_ckpt
cfg["save_ckpt"] = save_ckpt
cfg["resume"] = str(train_resume).lower() in ("true", "1", "yes", "y")
cfg["routes_xml"] = routes_xml
if warmup_str:
    cfg["warmup_steps"] = int(warmup_str)
with open(out_cfg, "w") as f:
    json.dump(cfg, f, indent=2)
PYEOF
  RESULT="$HERE/runs/disco_rl/train_${EXP_TAG}_rollout_log.json"
  RESUME_EVAL=${RESUME:-False}
elif [ "$MODE" = "eval_dev" ] || [ "$MODE" = "eval_disco" ]; then
  AGENT="$HERE/b2d_agent/world4scorer_agent.py"
  if [ "$RAW_CKPT" != "-" ]; then
    EVAL_CKPT="$RAW_CKPT"
  elif [ -n "${CKPT_PATH:-}" ]; then
    EVAL_CKPT="$CKPT_PATH"
  else
    EVAL_CKPT="bench2drive/runs/disco_rl/w4s_disco_${EXP_TAG}.ckpt"
  fi
  CFG="$HERE/runs/disco_rl/eval_disco_${EXP_TAG}_config.json"
  cat > "$CFG" <<EOF
{
  "ckpt": "${EVAL_CKPT}",
  "use_disco_residual": true
}
EOF
  RESULT="$HERE/runs/disco_rl/${MODE}_${EXP_TAG}_results.json"
  RESUME_EVAL=${RESUME:-False}
else
  echo "Unknown mode: $MODE (expected: train | eval_orig | eval_dev | eval_disco)" >&2
  exit 1
fi

# Only pass --resume=True when explicitly requested; otherwise omit --resume and back up any stale result JSON
# so evaluations of a new checkpoint NEVER silently reuse completed routes from an earlier run.
RESUME_ARG=""
if [[ "${RESUME_EVAL,,}" =~ ^(true|1|yes|y)$ ]]; then
  RESUME_ARG="--resume=True"
else
  if [ -f "$RESULT" ]; then
    rm -f "$RESULT"
  fi
fi

cd "$BENCH2DRIVE_ROOT" && exec env CUDA_VISIBLE_DEVICES=$GPU python \
  leaderboard/leaderboard/leaderboard_evaluator.py \
  --routes="$ROUTES" $SUBARG --repetitions=1 --track=SENSORS \
  --checkpoint="$RESULT" \
  --agent="$AGENT" --agent-config="$CFG" \
  $RESUME_ARG --port="${PORT:-2000}" --traffic-manager-port="${TM_PORT:-8000}" --timeout=600 \
  --gpu-rank="$GPU"
