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

source "$HERE/disco_env.sh"
cd "$BENCH2DRIVE_ROOT"

MODE=${1:-train}
export DISCO_TRAIN_ROLLOUT=0
unset DISCO_SERVER_SOCK
if [ "$MODE" = "train" ]; then
  export DISCO_TRAIN_ROLLOUT=1
  DEFAULT_ROUTES="$BENCH2DRIVE_ROOT/leaderboard/data/bench2drive_rl_train.xml"
  [ -f "$DEFAULT_ROUTES" ] || python "$HERE/tools/build_rl_train_routes.py"
elif [ "$MODE" = "eval_dev" ]; then
  DEFAULT_ROUTES="$BENCH2DRIVE_ROOT/leaderboard/data/bench2drive_rl_dev20.xml"
  [ -f "$DEFAULT_ROUTES" ] || python "$HERE/tools/build_rl_train_routes.py"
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

SUBARG=""
[ "$SUBSET" != "-" ] && SUBARG="--routes-subset=$SUBSET"

if [[ ! $EXP_TAG =~ ^[A-Za-z0-9_-][A-Za-z0-9_.-]*$ ]]; then
  echo "Use a simple experiment tag" >&2
  exit 2
fi
CFG_DIR="$HERE/runs/disco_rl"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  CFG_DIR="$CFG_DIR/preflight"
fi
mkdir -p "$CFG_DIR"
[[ -r "$ROUTES" ]] || { echo "Missing routes $ROUTES" >&2; exit 1; }
python - "$ROUTES" "$SUBSET" "$RAW_ROUTES" "$MODE" <<'PYEOF'
import json, os, sys
from pathlib import Path
from disco_runner import MANIFEST, validate_suite, validate_maps
from drivable import route_towns
routes, subset, raw, mode = sys.argv[1:]
if raw == "-" and mode in ("train", "eval_dev"):
    manifest = json.loads(MANIFEST.read_text())
    validate_suite(manifest)
    validate_maps(manifest, [routes], os.environ["CARLA_ROOT"], subset)
else:
    route_towns([routes], subset)
PYEOF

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
  CFG="$CFG_DIR/train_${EXP_TAG}_config.json"
  python - "$HERE/b2d_agent/disco_config.json" "$CFG" "$INIT_CKPT" "$SAVE_CKPT" "$TRAIN_RESUME" "$ROUTES" "${WARMUP_STEPS:-}" "$SUBSET" <<'PYEOF'
import json, sys
base_cfg, out_cfg, init_ckpt, save_ckpt, train_resume, routes_xml, warmup_str, subset = sys.argv[1:]
with open(base_cfg, "r") as f:
    cfg = json.load(f)
cfg["ckpt"] = init_ckpt
cfg["save_ckpt"] = save_ckpt
cfg["resume"] = str(train_resume).lower() in ("true", "1", "yes", "y")
cfg["routes_xml"] = routes_xml
cfg["routes_subset"] = subset
if warmup_str:
    cfg["warmup_steps"] = int(warmup_str)
from pathlib import Path
if cfg["resume"] and not Path(save_ckpt).is_file():
    raise FileNotFoundError(f"Cannot resume without {save_ckpt}")
if not cfg["resume"] and Path(save_ckpt).resolve() == Path(init_ckpt).resolve():
    raise ValueError("Save to a different path from the initial model")
for key in ("ckpt", "vocab_npz", "disco_ckpt"):
    if not Path(cfg[key]).is_file():
        raise FileNotFoundError(cfg[key])
from drivable import validate_rasters
validate_rasters(cfg["drivable_dir"], [routes_xml], subset)
cfg["metrics_jsonl"] = save_ckpt + ".jsonl"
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
  CFG="$CFG_DIR/eval_disco_${EXP_TAG}_config.json"
  python - "$CFG" "$EVAL_CKPT" <<'PYEOF'
import json, sys
from pathlib import Path
cfg, weights = sys.argv[1:]
if not Path(weights).is_file():
    raise FileNotFoundError(weights)
Path(cfg).write_text(json.dumps({"ckpt": str(Path(weights).resolve()), "use_disco_residual": True}))
PYEOF
  RESULT="$HERE/runs/disco_rl/${MODE}_${EXP_TAG}_results.json"
  RESUME_EVAL=${RESUME:-False}
else
  echo "Unknown mode: $MODE (expected: train | eval_orig | eval_dev | eval_disco)" >&2
  exit 1
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "Checked $MODE routes=$ROUTES config=$CFG"
  exit 0
fi

# Only pass --resume=True when explicitly requested; otherwise omit --resume and back up any stale result JSON
# so evaluations of a new checkpoint NEVER silently reuse completed routes from an earlier run.
RESUME_ARG=""
if [[ "${RESUME_EVAL,,}" =~ ^(true|1|yes|y)$ ]]; then
  RESUME_ARG="--resume=True"
else
  if [ -f "$RESULT" ]; then
    mv "$RESULT" "$RESULT.$(date +%Y%m%d_%H%M%S).bak"
  fi
fi

exec env CUDA_VISIBLE_DEVICES=$GPU python \
  leaderboard/leaderboard/leaderboard_evaluator.py \
  --routes="$ROUTES" $SUBARG --repetitions=1 --track=SENSORS \
  --checkpoint="$RESULT" \
  --agent="$AGENT" --agent-config="$CFG" \
  $RESUME_ARG --port="${PORT:-2000}" --traffic-manager-port="${TM_PORT:-8000}" --timeout=600 \
  --gpu-rank="$GPU"
