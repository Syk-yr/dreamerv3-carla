# Shared shell setup. Source from the Bench2Drive entrypoints after setting HERE.
if [[ "${CONDA_DEFAULT_ENV:-}" != plan ]]; then
  if [[ -f /root/miniconda3/etc/profile.d/conda.sh ]]; then
    source /root/miniconda3/etc/profile.d/conda.sh
    conda activate plan
  elif command -v conda >/dev/null && conda env list | grep -q '^plan '; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate plan
  fi
fi
if [[ "${CONDA_DEFAULT_ENV:-}" != plan ]]; then
  echo "Could not activate conda environment plan" >&2
  exit 1
fi
export CARLA_ROOT=${CARLA_ROOT:-/root/autodl-tmp/CARLA_0.9.15}
export BENCH2DRIVE_ROOT=${BENCH2DRIVE_ROOT:-$(dirname "$HERE")}
export PYTHONPATH=$BENCH2DRIVE_ROOT:$BENCH2DRIVE_ROOT/leaderboard:$BENCH2DRIVE_ROOT/scenario_runner:$CARLA_ROOT/PythonAPI/carla:$CARLA_ROOT/PythonAPI:$HERE:$(dirname "$HERE"):${PYTHONPATH:-}
export SCENARIO_RUNNER_ROOT=$BENCH2DRIVE_ROOT/scenario_runner LEADERBOARD_ROOT=$BENCH2DRIVE_ROOT/leaderboard
export IS_BENCH2DRIVE=True HF_HUB_OFFLINE=1 DISCO_STRICT_ROUTES=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
