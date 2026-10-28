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

运行前需要 CARLA 服务端及对应地图、HR 的 Python 依赖和当前观测分辨率匹配的 birdview H5 地图。缺失 H5 时环境启动前会输出生成命令；Town12/13 地图占用内存较大，建议先用 `b2d_town15` 做单实例检查。启动器会结束所选 RPC 端口上的现有进程，因此请先选择空闲端口，并通过 `port=...` 指定。
