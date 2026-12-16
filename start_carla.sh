#!/usr/bin/env bash
# CARLA 0.9.15 headless launch. Only the simulator drops privileges.
set -euo pipefail
port=${1:-2000}
gpu=${2:-0}
root=${3:-${CARLA_ROOT:-/root/autodl-tmp/CARLA_0.9.15}}
user=${CARLA_RUN_USER:-carla_runner}
[[ $port =~ ^[0-9]+$ && $gpu =~ ^[0-9]+$ ]] || { echo "Invalid CARLA port or GPU" >&2; exit 2; }
if (( EUID == 0 )); then
    # Do not recursively change ownership or expose the contents of /root.
    uid=$(id -u "$user")
    (( uid > 0 )) || { echo 'CARLA_RUN_USER must be unprivileged' >&2; exit 2; }
    exec setpriv --reuid="$uid" --regid="$(id -g "$user")" --init-groups \
        --no-new-privs --reset-env /bin/bash "$0" "$port" "$gpu" "$root"
fi
cd "$root"
bin=./CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping
[[ -x $bin ]] || { echo "Missing executable or access denied: $root/$bin" >&2; exit 1; }
if [[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-$HOME/.cache/carla-runtime}"
mkdir -p -m 700 "$XDG_RUNTIME_DIR"
ulimit -c 0
echo "[CARLA] user=$(id -un) port=$port gpu=$gpu root=$root"
# Native client faults skip Python atexit. Let Linux terminate this worker's
# simulator if its evaluator disappears, even after the UID transition.
guard=()
if command -v setpriv >/dev/null; then
    guard=(setpriv --pdeathsig KILL --)
fi
exec "${guard[@]}" "$bin" CarlaUE4 -RenderOffScreen -nosound "-carla-rpc-port=$port" "-graphicsadapter=$gpu"
