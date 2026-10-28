# Bench2Drive 场景/道路设置接入 HR

> 此文为早期设计记录，部分路径、失败处理和运行命令已过时。请以 [环境切换说明](bench2drive_switch.md) 和当前代码为准；场景为近似实现，不是官方 ScenarioRunner 评测。

本文说明如何把 `E:\code\Bench2Drive-0.0.4` 的**道路设置**（城镇、路线 waypoints、天气时间线）和**场景设置**（44 类场景的类型、触发点、distance/direction/speed 等参数）嵌入 HR 的在线训练框架，以及在 HR 的 500 步 episode 约束下做了哪些必要近似。

一句话：训练入口从

```bash
python -u dreamer.py --config-name train_dreamer
```

改为

```bash
python -u dreamer.py --config-name train_b2d
```

或只改一行 `configs/train_dreamer.yaml`：

```yaml
defaults:
  - train_envs: b2d_town12   # 原来是 lb_data（Endless-v0）
```

---

## 1. 嵌入了什么

| 层 | 内容 | 位置 |
|---|---|---|
| 数据 | Bench2Drive 0.0.4 的 5 份路线 XML + weather.xml（原样拷贝） | `envs/bench2drive/data/` |
| 解析 | 路线、waypoints、天气、`<scenarios>`/trigger/参数，纯标准库 | `envs/bench2drive/route_parser.py` |
| 场景目录 | 46 个 XML 场景类型、5 项能力映射、交互 family、天气预设 | `envs/bench2drive/catalog.py` |
| 配置 | env 配置校验、按城镇/场景/能力过滤、任务目录构建 | `envs/bench2drive/config.py` |
| 道路 | 稀疏 keypoint → 用地图 `GlobalRoutePlanner` 生成 2 m 密集路线；取 trigger 前 `approach_distance` 的窗口 | `envs/bench2drive/route_builder.py` |
| 场景演员 | 按 family 生成静态障碍、慢车、切入、行人过街、车流、对向车 | `envs/bench2drive/scene_builder.py` |
| 演员运行时 | 生成/控制/销毁演员，失败只跳过不中断训练 | `envs/bench2drive/scene_actors.py` |
| 天气 | XML 天气时间线 + `-1` 字段回退 + 按路线进度插值 | `envs/bench2drive/weather.py` |
| 环境 | `Bench2Drive-v0`，复用 HR 的观测/奖励/终止/僵尸交通 | `envs/carla_gym/envs/suites/bench2drive_env.py` |
| 配置 | `b2d_town12` / `b2d_town13` / `b2d_benchmark` + `train_b2d.yaml` | `configs/train_envs/`, `configs/train_b2d.yaml` |
| 自检 | 无需 CARLA 的数据/配置/路线/场景生成检查 | `tools/check_bench2drive_integration.py` |

**没有嵌入**：Bench2Drive `scenario_runner` 的 py_trees 行为树、其 44 个场景类的逐帧脚本行为、B2D 评测指标（Driving Score / Success Rate / Efficiency 等）。本接入用 family 级近似演员替代，详见第 5 节。

---

## 2. 数据来源

数据从 `E:\code\Bench2Drive-0.0.4\leaderboard\data\` 原样复制，SHA-256 已在拷贝时校验：

| 文件 | 用途 | 规模 |
|---|---|---|
| `routes_training.xml` | B2D 训练道路（Town12） | 90 条 5–10 km 路线，4629 个场景实例 |
| `routes_validation.xml` | B2D 验证道路（Town13） | 20 条，1786 个场景实例 |
| `bench2drive_0.0.4_val.xml` | 0.0.4 评测集 | 220 条 = 42 类场景，Town12/13/15 为主 |
| `bench2drive220.xml` | 旧 220 评测集 | 220 条 = 44 类场景 |
| `drivetransformer_bench2drive_dev10.xml` | Dev10 快速验证 | 10 条 |
| `weather.xml` | weather_id → 天气 | 供参考/扩展 |

> 0.0.4 训练集在 HuggingFace 上是 44 场景 × 25 = 1100 条采集路线，本仓库的 `routes_training.xml` 是官方发布的 90 条长路线（每条 5–10 km、含大量场景），两者用途一致：都是"路线上分布着场景"。若要改用自己生成的 1100 条 XML，把 `route_file` 指向该文件即可（见 3.2）。

许可：数据来自 Bench2Drive（CC-BY-NC-ND），仅用于研究；引用方式见其 README。

---

## 3. 使用方式

### 3.1 训练（Town12 / B2D 训练道路）

```bash
python -u dreamer.py --config-name train_b2d \
    --logdir ./log_b2d_town12 --configs defaults
```

- `--config-name train_b2d`：Hydra 主配置，`train_envs: b2d_town12`。
- `--configs` 仍选择 `configs.yaml` 里的超参组（`defaults` 即可）。
- 启动 1 个 CARLA server（端口 30020），env 数 = `train_envs` 条目数。

想保留原入口，只改一行：

```yaml
# configs/train_dreamer.yaml
defaults:
  - train_envs: b2d_town12
```

**先用 Town15 做一次端到端冒烟**（Town15 的 birdview h5 只有 ~137 MB，Town12/13 分别是 2.3 GB / 4.4 GB，见第 7 节）：

```bash
python -u dreamer.py --config-name train_b2d \
    train_envs=b2d_town15 --logdir ./log_b2d_smoke
```

Hydra 允许在命令行覆盖分组，`train_envs=b2d_town15` 等价于改 `train_b2d.yaml` 的默认值。

### 3.2 换数据 / 换城镇

```yaml
# configs/train_envs/b2d_town12.yaml
route_file: training        # 别名：training | validation | 220 | val | dev10
                            # 也可以写绝对路径：/data/my_b2d_1100.xml
carla_map: Town12           # XML 里的 town 必须与它一致，否则任务为空并报错
```

`route_file` 的别名解析见 `envs/bench2drive/route_parser.py` 的 `ROUTE_FILES`。自定义 XML 必须保持 Bench2Drive 格式（`<route id town>` + `<waypoints><position>` + `<scenarios><scenario>` + 可选 `<weathers>`）。

### 3.3 按能力/场景筛选

```yaml
# 只训练 Merging + Overtaking 相关场景
scenario_abilities: [Merging, Overtaking]

# 或只训练指定场景类型
scenario_types: [ParkingExit, ConstructionObstacle, StaticCutIn]

# 只跑指定 XML route id
route_ids: [0, 3, 17]
```

能力名来自 B2D `tools/ability_benchmark.py`：
`Overtaking`、`Merging`、`Emergency_Brake`、`Give_Way`、`Traffic_Signs`。

### 3.4 关闭/收敛场景演员

```yaml
scenario_actors: all     # all（默认）| static（只保留静态障碍/慢车）| off（只有道路+天气+僵尸交通）
max_scene_actors: 4      # 每个 episode 最多生成几个场景演员
actor_activation_distance: 45.0   # 切入/行人演员在自车进入 45 m 内才启动
```

`scenario_actors: static` 的效果是：`route_obstacle`/`slow_lead` 仍生成，`cut_in`/`crossing`/`flow`/`oncoming` 不生成。适合先验证奖励/终止再逐步加场景。

### 3.5 多环境并行

`configs/train_envs/*.yaml` 的每个列表项都会启动一个 CARLA server（端口 30020、30025 …）。例如 3 个 Town12 环境：

```yaml
- env_id: Bench2Drive-v0
  env_configs: {carla_map: Town12, route_file: training, ...}
  gpu: [0]
- env_id: Bench2Drive-v0
  env_configs: {carla_map: Town12, route_file: training, ...}
  gpu: [1]
- env_id: Bench2Drive-v0
  env_configs: {carla_map: Town12, route_file: training, ...}
  gpu: [2]
```

注意大图内存，见第 7 节。

---

## 4. 配置项

| 键 | 默认 | 含义 |
|---|---|---|
| `route_file` | `training` | 数据别名或 XML 路径 |
| `carla_map` | — | CARLA 城镇，必须与 XML 的 `town` 一致 |
| `scenario_types` | `[]` | 场景类型白名单，空 = 全部 |
| `scenario_abilities` | `[]` | 能力白名单，与 `scenario_types` 取并集 |
| `route_ids` | `[]` | XML route id 白名单 |
| `max_tasks` | `1200` | (route, scenario) 任务上限，按场景类型分层等距抽样；`0` = 不限 |
| `spawn_mode` | `near_scenario` | `near_scenario`：在 trigger 前 `approach_distance` 处出生；`start`：从路线起点出生（长路线会开不到场景） |
| `approach_distance` | `60.0` | 出生点距 trigger 的米数 |
| `max_route_len` | `600.0` | 出生后保留的路线长度（也是成功判定的终点） |
| `scene_distance_cap` | `60.0` | 把 B2D 的 `distance` 参数（常见 120 m）压缩到 episode 可达范围 |
| `route_resolution` | `2.0` | 密集路线采样间隔（m），与 B2D `interpolate_trajectory` 的 1–2 m 同量级 |
| `scenario_actors` | `all` | `all` / `static` / `off` |
| `actor_activation_distance` | `45.0` | 场景演员的启动距离 |
| `max_scene_actors` | `4` | 每 episode 演员上限 |
| `weather_mode` | `xml` | `xml`：按 XML；`group`：按 `weather_group` 随机预设；`fixed`：`weather_name` |
| `weather_group` | `train` | `train` / `new` / `all` / `simple` / `eval`，或任意 CARLA 预设名 |
| `weather_name` | `ClearNoon` | `weather_mode: fixed` 时使用 |
| `weather_follow_route` | `true` | 按 episode 进度插值 XML 天气时间线 |
| `num_zombie_vehicles` | `[60, 100]` | 僵尸车数量区间（沿用 HR） |
| `num_zombie_walkers` | `[1, 2]` | 僵尸行人数量区间（HR 当前 handler 未启用行人，仅透传） |

---

## 5. 场景设置如何映射（与 B2D 原版的差异）

### 5.1 道路

- **评测/Dev10 路线**：XML 自带 ~2 m 一点的高密度 waypoints，直接使用。
- **训练/验证路线**：XML 只有稀疏 keypoint（几百米一个），用 CARLA 地图的 `GlobalRoutePlanner`（`envs/carla_gym/core/task_actor/common/navigation/global_route_planner.py`）在 trigger 附近 ±几百米内插成 2 m 路线，避免对整条 10 km 路线做 A*。
- **出生点**：B2D 评测从路线起点出发跑完整条路线；HR 的 episode 只有 `max_step=500`（约 20 s、~150 m），因此默认在 **trigger 前 60 m** 出生，保证 500 步内真的遇到场景。
- **终点**：出生后 `max_route_len` 米处即路线完成（`success`），不是 B2D 的原始终点。

### 5.2 天气

- XML `<weathers>` 是 `(route_percentage, 字段)` 时间线。
- Bench2Drive 用 `-1` 表示"不修改该字段"。本实现逐字段回退到 `carla.WeatherParameters` 默认值；若整条时间线都是 `-1`（0.0.4 val 中有 10 条），改用 `weather_group`。
- 短路线（评测集）episode 覆盖整条路，百分比精确；长训练路线用 episode 进度近似整条路线进度。

### 5.3 场景演员（近似）

`<scenario>` 里只有类型、trigger 和参数；真正的演员摆放/行为在 B2D 的 py_trees 场景类里。这里按 family 近似：

| family | 场景类型（示例） | 近似行为 |
|---|---|---|
| `route_obstacle` | Accident、ConstructionObstacle、ParkedObstacle、HazardAtSideLane、VehicleOpensDoorTwoWays、BlockedIntersection | 在 trigger 后 `distance` 处（受 `scene_distance_cap` 限制）生成静止车辆；`TwoWays` 在对向车道再加一辆；`Hazard/OpensDoor` 放路肩 |
| `slow_lead` | HardBreakRoute、MergerIntoSlowTraffic(V2) | 自车道前方慢车；HardBreak 在自车 30 m 内急刹 |
| `cut_in` | StaticCutIn、ParkingCutIn、ParkingExit、HighwayCutIn、SequentialLaneChange | 相邻车道/停车位生成车辆，沿短路线并入自车道 |
| `crossing` | PedestrianCrossing、DynamicObjectCrossing、ParkingCrossingPedestrian、VehicleTurningRoutePedestrian、CrossingBicycleFlow | 在 trigger 附近生成行人，自车进入 `actor_activation_distance` 后横穿（自行车流用行人近似） |
| `flow` | EnterActorFlow(V2)、InterurbanActorFlow(Advanced)、HighwayExit、Signalized/NonSignalizedJunctionTurn、JunctionLeftTurnEnterFlow、VehicleTurningRoute | 在对向车道生成来车，向自车方向行驶（近似路口汇入/横穿车流） |
| `oncoming` | OppositeVehicleTakingPriority、OppositeVehicleRunningRedLight、InvadingTurn | 对向车道来车，逆着自车路线驶来 |
| `none` | Vanilla*、T_Junction、PriorityAtJunction、ControlLoss、YieldToEmergencyVehicle | 不生成演员，只有道路、红绿灯/停止标志和僵尸交通 |

**有意不近似**：

- `ControlLoss`：B2D 里是对自车施加失控，HR 的 RL 动作接口无法表达；
- `YieldToEmergencyVehicle`：B2D 的救护车从自车**后方**出现，而 HR 从路线窗口起点出生，生成在后方会立刻与自车重叠；
- `CrossingBicycleFlow`：用行人演员近似，而不是自行车。

这些场景仍然保留在任务目录里（可通过 `scenario_types` 选择），只是不会生成专属演员。

### 5.4 这不是 B2D 闭环评测

训练 reward/terminal 仍是 HR 的 `ValeoAction` / `Valeo`，不是 B2D 的 Driving Score。若要做 B2D 评测，应使用原版 `leaderboard_evaluator.py`，本接入不替代它。

---

## 6. 自检

不需要 CARLA/GPU：

```bash
python tools/check_bench2drive_integration.py --root .
python tools/check_bench2drive_integration.py --root . --summary   # 打印城镇/场景统计
```

覆盖：5 份 XML 的路线/场景/trigger 数量、全部场景类型都有 family、能力映射、配置校验、过滤与 `max_tasks`、天气插值与 `-1` 回退、稀疏/密集路线窗口、46 类场景的演员生成、所有改动文件语法。当前 **300+ 项检查全部通过**（含一次 stub 基类的环境冒烟）。

这些检查使用假的 `carla` 对象，**不能替代**真实 CARLA 的启动验证；首次训练仍应观察前几个 episode 的日志：

```text
[bench2drive] town=Town12 route_file=training tasks=1200 ...
[bench2drive] episode route=... scenario=StaticCutIn actors=1/1 weather=WeatherTimeline(...)
```

---

## 7. 性能与内存

- **大图 birdview 地图**：`chauffeurnet` 会把 `maps/TownNN.h5` 的 `road` 整幅读进内存。
  - Town12：47990×47990 uint8 ≈ **2.3 GB/进程**
  - Town13：66331×66331 uint8 ≈ **4.4 GB/进程**
  - Town15：11689×11689 uint8 ≈ **137 MB/进程**
- 每个 CARLA server 还要 ~6 GB RAM / 2.5 GB VRAM。Town13 建议单环境、`parallel: false`，或重新生成低 `pixels_per_meter` 的 h5。
- 路线窗口构建使用 `GlobalRoutePlanner`（大图首次初始化几秒到几十秒），之后按 episode 缓存（`route_cache_size`）。
- 每 episode 生成 ≤ `max_scene_actors` 个演员；spawn 失败会打印并跳过，不中断训练。

---

## 8. 代码结构

```text
envs/bench2drive/
  __init__.py              导出解析/目录 API
  route_parser.py          XML → RouteSpec/ScenarioSpec/WeatherSample（纯标准库）
  catalog.py               46 场景类型 → family/ability，天气预设
  config.py                env 配置 + 任务目录（route, scenario）
  route_builder.py         keypoints → 2 m 密集窗口，spawn/trigger 定位
  scene_builder.py         family → ActorSpec（静态/跟车/切入/行人/对向）
  scene_actors.py          演员生成与逐帧控制（LocalPlanner / WalkerControl）
  weather.py               天气时间线、-1 回退、插值
  data/                    Bench2Drive XML（原样拷贝）
envs/carla_gym/envs/suites/bench2drive_env.py   Bench2Drive-v0
envs/carla_gym/carla_multi_agent_env.py         新增 3 个 episode 钩子（默认 no-op）
envs/carla_gym/core/task_actor/ego_vehicle/ego_vehicle_handler.py
                                                支持 spawn_index / align_spawn_to_road / route_plans
envs/carla_gym/core/task_actor/common/task_vehicle.py
                                                支持预计算 route_plan、apply_control
configs/train_b2d.yaml, configs/train_envs/b2d_*.yaml
tools/check_bench2drive_integration.py
```

新增环境的行为对 `Endless-v0` / `LeaderBoard-v0` 完全兼容：三个钩子默认是空实现，`TaskVehicle` 的 `route_plan` 参数默认为 `None`，`EgoVehicleHandler` 不传 `spawn_index` 时保留原来的随机出生逻辑。

---

## 9. 后续可扩展

1. **更真实的场景**：把 `scene_builder` 的 family 近似替换为按类型调用 B2D `scenario_runner` 的场景类（需要 `py_trees`/`ephem` 依赖，并与 HR 的 tick 循环对齐），其余接口不变。
2. **更多数据**：把 0.0.4 的 1100 条采集路线 XML 放进 `envs/bench2drive/data/`，`route_file` 指向它即可。
3. **按场景统计训练效果**：`Bench2DriveEnv.episode_summary()` 已提供 route/scenario 元数据，可接入 `utils/logger` 或 `simulate()` 的 episode 统计。
4. **B2D 指标**：在 `terminal/valeo.py` 的 `episode_stat` 外再算 Driving Score/Success，或直接接原版 evaluator。
