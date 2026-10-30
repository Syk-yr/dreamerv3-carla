# Roundabout 与 Bench2Drive 环境切换

从 HR 项目根目录运行；训练和测试使用同一个 Hydra 配置组 `train_envs`。Roundabout 沿用 `Endless-v0`，Bench2Drive 使用 `Bench2Drive-v0`。切换只需更换 `train_envs`，模型、观测、奖励和终止配置仍由 `configs/train_dreamer.yaml` 决定。下面示例为 Linux，按实际安装位置修改 CARLA 路径和输出目录。

```bash
# Roundabout Town03；Town15 将 lb_town03 换为 lb_town15
python dreamer.py train_envs=lb_town03 carla_sh_path=/path/to/CarlaUE4.sh --logdir /absolute/path/to/run

# Bench2Drive：Town12 训练集；使用 Town15 验证路段时改为 b2d_town15
python dreamer.py train_envs=b2d_town12 carla_sh_path=/path/to/CarlaUE4.sh --logdir /absolute/path/to/run_b2d

# 从已有训练目录中的 config.json 和 latest.pt 加载模型测试
python dreamer_test.py train_envs=lb_town03 test_logdir=/absolute/path/to/run test_episodes=10 carla_sh_path=/path/to/CarlaUE4.sh
python dreamer_test.py train_envs=b2d_town15 test_logdir=/absolute/path/to/run_b2d test_episodes=10 carla_sh_path=/path/to/CarlaUE4.sh
```

`dreamer.py` 的 `--logdir`、`--steps` 等是 Dreamer 参数；`train_envs=...`、`port=...` 等是 Hydra 参数，二者可一起使用。`--configs` 仍用于选择 `configs.yaml` 中的 Dreamer 配置。`dreamer_test.py` 使用训练目录里的 Dreamer 配置，环境由命令行的 `train_envs` 独立选择；`test_episodes` 默认为 500。测试按环境自身的任务采样，不等于官方 Bench2Drive leaderboard 评测。

`configs/train_envs/b2d_town12.yaml`、`b2d_town13.yaml`、`b2d_town15.yaml` 控制地图、XML 路线、场景筛选、接近距离、背景交通和天气。`route_file` 支持 `training`、`validation`、`220`、`val`、`dev10` 或 XML 文件路径；`scenario_types`、`scenario_abilities` 和 `route_ids` 留空表示不限制。`max_tasks: 0` 表示不限制任务数量。每个配置项的 `gpu` 列表决定启动的 CARLA 实例数，实例间 RPC 端口间隔为 5。

Bench2Drive 的路线和场景参数来自本项目内的 XML；场景参与者由 HR 的生成器近似实现，行为不等同于官方 ScenarioRunner 的行为树。生成场景、导航、闭环稳定性及评测指标仍需要在对应 CARLA 版本和地图中验证。

场景参与者受阻无法生成时，静态车辆先在原位及沿原方向前后最多 4 米范围内尝试；动态参与者保持原位置。每次场景必须生成所有计划的参与者，否则清理已生成的参与者及自车，不会记录不完整回合。训练最多尝试 5 次：先重试原任务，之后可切换到未尝试的任务；失败日志包含端口、Town、路线、场景、actor 和坐标，这种替换会影响任务采样分布。评估始终重试同一任务，耗尽次数后报错；蓝图缺失、CARLA 连接或其他非生成失败直接上抛。

运行前需要 CARLA 服务端及对应地图、HR 的 Python 依赖和当前观测分辨率匹配的 birdview H5 地图。缺失 H5 时环境启动前会输出生成命令；Town12/13 地图占用内存较大，建议先用 `b2d_town15` 做单实例检查。启动器会结束所选 RPC 端口上的现有进程，因此请先选择空闲端口，并通过 `port=...` 指定。

BEV 地图在 `CarlaMultiAgentEnv.__init__` 完成 CARLA 初始化后预先打开 H5 并检查元数据，早于首次 `reset()` 创建自车；Bench2Drive 和 Roundabout 都自动生效。`chauffeurnet` 和 `chauffeurnet_label` 共用进程内的只读数据集缓存；每帧只读取仿射裁剪所需的区域。HDF5 每层使用最多 4 MiB 的像素块缓存（三层合计 12 MiB，不包括文件元数据和输出图像），最近使用的 4 张地图保留打开状态；已绑定自车仍持有其所需的数据集。

`attach_ego_vehicle()` 仍按自车实际所在世界检查地图。若初始化预加载 Town12，而绑定自车时已切换到 Town15，则自动打开 Town15 的缓存。也可在观测管理器创建后调用 `env.om_handler.preload_map('Town15')` 提前准备观测地图；该调用只打开本地 BEV 数据，不会执行服务端 `load_world`，也不会重建路线或交通管理器。多个训练进程各自维护有限的分块缓存，不跨进程传递 HDF5 句柄或 CARLA 对象。

三路 BEV 训练继续使用固定 Town12/13/15 的 server：

```bash
python dreamer.py train_envs=b2d_benchmark no_rendering=true carla_quality=Low --logdir /absolute/path/to/run_b2d
```

`configs/train_dreamer.yaml` 默认 `no_rendering: true`、`carla_quality: Low`。`-RenderOffScreen` 仅隐藏窗口，仍会渲染；这里通过 CARLA WorldSettings 真正关闭渲染，并在加载 Town 前设置、跨地图加载时保留。BEV 来自 H5 和 actor 状态，采样诊断图片仍可使用。需要 RGB 摄像头时设置 `no_rendering=false`，需要原画质时设置 `carla_quality=Epic`；启用摄像头且关闭渲染的冲突配置会报错。

训练和测试入口在创建模型前依次准备每个 worker 的首个场景，包括路线、参与车辆和首帧观测。首次 `reset()` 复用这份观测，不额外生成一轮场景；训练中保持固定 Town，每轮仍按原逻辑更换任务和重建场景 actor。断点权重先加载到 CPU，复制进模型后删除临时字典，避免 GPU 上保留第二份权重。此改动没有新增 optimizer/RNG 状态恢复语义。

离线检查：`python tools/test_carla_memory.py`；地图测速：`python tools/benchmark_bev_map_io.py`。2026-10-29 本地 Windows、OpenCV 4.9、真实 Town12/13/15 H5，沿每张地图第一条验证路线采样 200 帧，三层读取及裁剪平均分别 1.013 / 0.906 / 0.857 ms，p95 分别 1.716 / 1.642 / 1.545 ms；进程 RSS 增量合计约 11.6 MiB。原整图三层 uint8 数组理论合计约 19.11 GiB。该测试未启动 CARLA，不代表 Linux 冷磁盘读取、完整环境帧率或训练显存峰值；三 server 的实际恢复训练仍需在目标机器验证。
