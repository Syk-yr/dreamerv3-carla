# 在 HR 中连续运行 DiffusionDrive

从 HR 根目录启动，按 Ctrl+C 停止。

```bash
cd /home/syk/workspace/HR
/home/syk/miniconda3/envs/dreamer/bin/python navsim_test.py
```

默认读取 `configs/train_envs/lb_data.yaml`。每个启用的配置项启动对应地图，可配置多个 Town03、Town15 或其他支持的地图。HR 按配置顺序从 `port` 起每个实例递增 5，启动时需使用空闲端口。连接已启动的专用服务器可加 `navsim_run.start_server=false`，端口顺序相同。

每个服务器由一个环境进程控制。入口仅在初始化时调用一次 `envs.reset()`。到达终点、碰撞或其他 Valeo 终止条件触发后，`SubprocVecEnv` 在对应环境进程内自动重置。HR 从该地图的 `roundabout/<Town>/routes.xml` 随机取一条完整路线，允许重复。新车从重置后的第一帧重新规划，另一辆车沿用本回合的轨迹、控制器和规划节奏。两个环境同步步进，任一环境重置期间，另一环境会等待。

父进程加载一份 DiffusionDrive，输入为每辆车各自同步的三路 RGB、LiDAR、车辆运动状态及路线指令。每个环境按自己的仿真时间每 0.5 秒重新规划，同时到期的观测合并为一个批次。模型为每辆车输出 8 个局部轨迹点，对应端口的控制器每 0.05 秒计算油门、转向和制动。路线完成率由原始模型及仿真场景决定。

逐帧日志在 `outputs/navsim/run_<起始端口>_<时间>.jsonl`，可按 `port`、`episode` 和 `vehicle_id` 核对轨迹、控制量及终止原因。默认每个端口每 100 个控制步保存一张鸟瞰诊断图，位于 `outputs/carla_diagnostics/sim<端口>-*/`。设置 `agent.navsim.env_wrapper.kwargs.diagnostic_interval=0` 可关闭截图。

## 使用 Drift Planner

```bash
/home/syk/miniconda3/envs/dreamer/bin/python navsim_test.py --config-name drift
```

`configs/drift.yaml` 继承 DiffusionDrive 配置，使用相同的服务器、传感器、控制器和回合重置。默认 checkpoint 引用 `planner-navsim` 中的完整训练权重，anchor 存放在 HR 的 `agent/navsim/driftplanner/drift_assets/`。切换权重可传入 `navsim_run.checkpoint=<路径>`，模型会严格检查结构和 anchor。每个仿真器的日志与截图仍按端口区分。
