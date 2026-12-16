# 在 HR 中连续运行 DiffusionDrive

从 HR 根目录启动，按 Ctrl+C 停止。

```bash
cd /home/syk/workspace/HR
/home/syk/miniconda3/envs/dreamer/bin/python navsim_test.py
```

默认读取 `configs/train_envs/lb_data.yaml`。每个启用的配置项启动对应地图，可配置多个 Town03、Town15 或其他支持的地图。HR 按配置顺序从 `port` 起每个实例递增 5，启动时需使用空闲端口。连接已启动的专用服务器可加 `navsim_run.start_server=false`，端口顺序相同。

每个服务器由一个环境进程控制。入口仅在初始化时调用一次 `envs.reset()`。到达终点、碰撞或其他 Valeo 终止条件触发后，`SubprocVecEnv` 在对应环境进程内自动重置。HR 从该地图的 `roundabout/<Town>/routes.xml` 随机取一条完整路线，允许重复。新车从重置后的第一帧重新规划，另一辆车沿用本回合的轨迹、控制器和规划节奏。两个环境同步步进，任一环境重置期间，另一环境会等待。

父进程加载一份 DiffusionDrive，输入为每辆车各自同步的三路 RGB、LiDAR、车辆运动状态及路线指令。每个环境按自己的仿真时间每 0.5 秒重新规划，同时到期的观测合并为一个批次。模型为每辆车输出 8 个局部轨迹点，对应端口的控制器每 0.1 秒计算油门、转向和制动。路线完成率由原始模型及仿真场景决定。

逐帧日志在 `outputs/navsim/run_<起始端口>_<时间>.jsonl`，可按 `port`、`episode` 和 `vehicle_id` 核对轨迹、控制量及终止原因。默认每个端口每 100 个控制步保存一张鸟瞰诊断图，位于 `outputs/carla_diagnostics/sim<端口>-*/`。设置 `agent.navsim.env_wrapper.kwargs.diagnostic_interval=0` 可关闭截图。

## 使用 Drift Planner

```bash
/home/syk/miniconda3/envs/dreamer/bin/python navsim_test.py --config-name drift
```

`configs/drift.yaml` 继承 DiffusionDrive 配置，使用相同的服务器、传感器、控制器和回合重置。默认 checkpoint 引用 `planner-navsim` 中的完整训练权重，anchor 存放在 HR 的 `agent/navsim/driftplanner/drift_assets/`。切换权重可传入 `navsim_run.checkpoint=<路径>`，模型会严格检查结构和 anchor。每个仿真器的日志与截图仍按端口区分。

## CARLA 相机外观对齐

两套规划器共用 `navsim_run.camera_profile`。默认值为 `null`。在 HR 根目录使用 dreamer 环境运行，按模型选择一条命令。

```bash
python navsim_test.py navsim_run.camera_profile=outputs/camera_alignment/diffusion_fda_adabn.pt
python navsim_test.py --config-name drift navsim_run.camera_profile=outputs/camera_alignment/drift_fda_adabn.pt
```

仅用 FDA 时，两套模型共用 `outputs/camera_alignment/navsim_fda.pt`。仅用 AdaBN 时，分别使用同目录的 `diffusion_adabn.pt`、`drift_adabn.pt`。带 AdaBN 的文件绑定对应 checkpoint。规划器在载入时校验权重摘要，全部服务器用同一组冻结的统计量推理。

FDA 在 NAVSIM 原有裁剪和缩放后，分别处理左、前、右视图。默认每个颜色通道取中心 7×7 个傅里叶系数，向 NAVSIM 的平均幅度混合 35%，保留当前帧相位。AdaBN 使用无标签 CARLA 相机和同帧 LiDAR 通过原有融合骨干，在图像编码器的 BatchNorm 层重新估计均值和方差。组合配置在启用 FDA 后采集这些统计量。更换相机标定、渲染设置或部署天气分布后，可用相应的新样本重新估计。

### 重建参考和统计量

以下命令使用独立输出目录。采集器复用 HR 环境、传感器和 PID 控制器，每张地图随机选 4 条校准路线和 2 条留出路线。每条路线在前 6 秒内每秒保存一次三路拼接相机、LiDAR 张量和车辆状态，终止时提前结束。

```bash
cd /home/syk/workspace/HR
out=outputs/camera_alignment_new
python -m agent.navsim.calibrate_camera reference \
  --blobs /mnt/F/navsim/sensor_blobs/trainval \
  --split /home/syk/workspace/planner-navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml \
  --output "$out/navsim_fda.pt"
for town in Town03 Town15; do
  python -m agent.navsim.collect_camera_samples port=26880 \
    train_envs.0.env_configs.carla_map="$town" +sample_dir="$out/samples" \
    agent.navsim.env_wrapper.kwargs.diagnostic_interval=0 || break
done
for planner in diffusion drift; do
  python -m agent.navsim.calibrate_camera adabn --planner "$planner" \
    --reference "$out/navsim_fda.pt" --samples "$out/samples/calibration" \
    --output "$out/${planner}_fda_adabn.pt" || break
done
```

仅校准 AdaBN 时省略 `--reference` 并指定独立输出文件。独立检查使用 `samples/holdout`。本次对比图、逐地图图像指标和两套模型的离线回放结果保存在 `outputs/camera_alignment/`。

## 用 HRSSM 重选 Drift 候选轨迹

在 HR 根目录和 dreamer 环境运行。两种模式共用 `drift_hrssm.py`、`configs/drift_hrssm.yaml`、NAVSIM 相机选项和 `configs/train_envs/lb_data.yaml`。每个环境对应一个 CARLA server，启动时初始化一次，完成或碰撞时由原向量环境重置。默认 10 Hz 控制、每 0.5 s 重规划，按 Ctrl+C 结束。

```bash
cd /home/syk/workspace/HR
# 从零训练 HRSSM，首次启动使用 Drift 的原生排序采集。
python drift_hrssm.py hrssm.mode=train
# 从上述训练目录恢复评测；10 步对应 1 秒，15 步对应 1.5 秒。
python drift_hrssm.py hrssm.mode=test hrssm.horizon=10
# 使用本机已验证接口的短程模型，直接跑 15 步推演。
python drift_hrssm.py hrssm.run_dir=outputs/drift_hrssm_check_1118 hrssm.horizon=15
```

已有原生 10 Hz Dreamer 模型时，用 `hrssm.init_dir=/绝对路径/训练目录` 初始化，目录需要 `config.json` 和 `latest.pt`。配置中的 `carla_fps=10`、`action_repeat=1` 定义单步时间。优先恢复 `hrssm.run_dir` 中现有的模型。新训练默认保存在 `outputs/drift_hrssm_10hz`，每 100 次更新、正常结束或 Ctrl+C 时保存已完成的训练更新。用 `hrssm.steps=N` 限制本次运行的向量环境步数。前台配置和离线校准好的 Drift 相机文件仍可通过 `navsim_run.camera_profile` 指定。

### 桥接和推演

Drift 输出 20×8 个局部位姿，第三维为相对车身的航向角（弧度）。每个候选取原点和 0.5、1.0、1.5 s 三个位置，用航向指定三次 Hermite 样条的切线方向。初始速度来自实车观测。每 0.1 s 由曲率和目标前向速度计算动作，纵向以 3 m/s² 加速和 6 m/s² 制动为默认名义满量程，逐步限制可达速度。转向按 `-atan(L·κ)/δmax` 归一化到 CARLA 的右正约定。轴距和最大轮转角来自每回合的车辆物理参数，按当前速度修正转向曲线，在这次短推演内固定。油门和制动的物理响应还会随车速、挡位、坡度而变，这些标度可通过 `hrssm.accel`、`hrssm.brake` 调整。

每个真实帧使用 BEV、HR 状态和上一步真实执行动作更新该环境的后验。重规划时将同一后验扩展为 20 份，把环境和候选合成一个批次；时间维按顺序执行 10 或 15 次确定性 `img_step`。CARLA 在两次重规划之间执行得分最高候选的前 5 个动作。重置后的第一帧清除该环境的历史动作、后验和旧计划，立即重新规划。

### 显式评分

对第 k 个预测后继状态，记奖励为 rₖ，续存头均值为 cₖ，风险头给出的距危险步数为 dₖ。风险尺度 τ 取训练时风险窗口的一半，最小为 1 步。分数由以下量直接计算。

| 项 | 定义 |
|---|---|
| 危险程度 D | 取各步 exp(−max(dₖ,0)/τ) 的最大值。这是距危险步数的单调变换。|
| 续存 S | 各步 cₖ 的连乘。终止语义沿用 HRSSM 的训练标签。|
| 回报 R | rₖ 按此前各步的续存乘积加权，除以推演步数，记为 r̄。R = (1 + tanh(r̄ / reward_scale))/2。|
| 路线进度 P | 取候选终点在当前路线折线上的前进弧长，扣除终点横向偏差，用可达行程封顶，再除以限速下理论行程并裁剪到 [0,1]。|
| 舒适度 C | 1 / (1 + 平均代价)。每步代价为纵向加速度、横向加速度和纵向 jerk 分别除以 3 m/s²、3 m/s²、8 m/s³ 后的平方和。首步 jerk 使用上一次执行的动作。|

**score = S × (1 − D) × (5P + 5R + 2C) / 12。** 得分相同时使用 Drift 的原始置信分打破平局。P 和 C 为桥接轨迹的几何及动作估计，奖励、续存和风险来自候选各自的 HRSSM 推演。这里没有可直接解码的道路边界、碰撞责任或未来车辆框，不能将此分数读作 NAVSIM EPDMS。候选条件推演借鉴 WoTE 和 World4Scorer；乘法安全项与加权效用参考 NAVSIM 的指标设计。[WoTE](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_End-to-End_Driving_with_Online_Trajectory_Evaluation_via_BEV_World_Model_ICCV_2025_paper.pdf) · [World4Scorer](https://github.com/World4Scorer/World4Scorer) · [NAVSIM 指标](https://github.com/autonomousvision/navsim/blob/main/docs/metrics.md)

### 训练数据与验证

训练仅更新 HRSSM 及其原有预测头。从零训练时默认前 100 次更新由 Drift 选择轨迹，之后由显式评分选择；使用已有 Dreamer 权重初始化时可立即重选。完整真实回合写到 `run_dir/train_eps`，重用原风险标注、回放采样和 `WorldModel._train`。结束帧保存该回合实际执行动作和终止观测，下一回合从零动作和新观测开始。评测冻结模型。日志按端口记录选中的模式、全部候选分项、下发控制和真实仿真时间。可用 `python -m pytest -q agent/navsim/drift_planner/test_rollout.py` 检查运动学和评分。

桥接没有可训练参数。CUDA 默认融合并重用计算图，首次规划或新批大小会有编译、捕获开销。关闭可使用 `hrssm.compile_bridge=false`。独立基准只计桥接，不含传感器传输、Drift 或 10/15 次 HRSSM 转移。
