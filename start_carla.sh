apt-get update && apt-get install -y --no-install-recommends \
  libvulkan1 libx11-6 libxext6 libxrandr2 libxi6 libxcursor1 libxinerama1 libxxf86vm1 \
  libgl1 libegl1 xvfb && \
(apt-get install -y --no-install-recommends libomp5 libsdl2-2.0-0 || true) && \
printf '#!/bin/sh\necho "$HOME"\n' > /usr/local/bin/xdg-user-dir && \
chmod +x /usr/local/bin/xdg-user-dir && \
mkdir -p /usr/share/vulkan/icd.d && \
cat << 'EOF' > /usr/share/vulkan/icd.d/nvidia_icd.json
{
    "file_format_version" : "1.0.0",
    "ICD": {
        "library_path": "libGLX_nvidia.so.0",
        "api_version" : "1.3.277"
    }
}
EOF
id carla_runner &>/dev/null || useradd -m -s /bin/bash carla_runner && \
usermod -aG video,render carla_runner 2>/dev/null || true && \
chmod 711 /root && chmod 755 /root/autodl-tmp && \
cat << 'EOF' > /root/start_carla.sh
#!/bin/bash
RPC_PORT="${1:-2000}"
GPU_ID="${2:-0}"
CARLA_DIR="${3:-/root/autodl-tmp/CARLA_0.9.15}"
RUN_USER="carla_runner"

if [ ! -d "$CARLA_DIR" ]; then
    echo "[Error] 未找到 CARLA 目录: $CARLA_DIR"
    exit 1
fi

chmod 711 /root
chmod 755 /root/autodl-tmp
chown -R "$RUN_USER:$RUN_USER" "$CARLA_DIR"

if [ -d "/dev/dri" ]; then
    echo "[Info] 启动 CARLA (Vulkan 离屏 | Port: $RPC_PORT | GPU: $GPU_ID)..."
    su "$RUN_USER" -c "
        export HOME=/home/$RUN_USER
        export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
        cd \"$CARLA_DIR\" && \
        ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=$RPC_PORT -graphicsadapter=$GPU_ID
    "
else
    echo "[Info] 启动 CARLA (Xvfb+OpenGL 离屏 | Port: $RPC_PORT | GPU: $GPU_ID)..."
    su "$RUN_USER" -c "
        export HOME=/home/$RUN_USER
        export __GLX_VENDOR_LIBRARY_NAME=nvidia
        cd \"$CARLA_DIR\" && \
        xvfb-run -a -s '-screen 0 1280x720x24' ./CarlaUE4.sh -opengl -nosound -carla-rpc-port=$RPC_PORT -graphicsadapter=$GPU_ID
    "
fi
EOF
chmod +x /root/start_carla.sh && echo "[OK] 环境部署完成，使用 bash /root/start_carla.sh 启动"