# 在 HR 中用 DiscoRL 微调轨迹

## 本轮优化版

在新主机上进入 `/root/HR` 并执行 `conda activate hr`。训练、续训和评测沿用 HR 的入口格式。以下三条命令分别启动或续训工作副本、评测该副本、评测本次独立对照所用的已发布权重。

```bash
python train_discorl.py discorl=guided
python train_discorl.py eval discorl=guided
python train_discorl.py eval discorl=release
```

- `guided` 按开发集选择的 12 个周期运行。每周期 2 个支持回合和 1 个查询回合。地图池为 Town12 和 Town15，默认调度在第 19 周期才切入 Town15。前 12 周期实际只训练 Town12。训练车流为混合，单模型评估默认标准车流。加 `traffic=dense` 切换高密度评估。
- `release` 只用于评估。默认加载训练种子 1002 的在线模型。加 `seed=2003` 选择另一训练种子，加 `mode=frozen`、`mode=ac` 或 `mode=aux` 选择同预算对照。工作目录在 `/root/autodl-tmp/HR-discorl/guided`，发布权重在 `/root/autodl-tmp/HR-discorl/release/credit_1226`，两者都按规划器、种子、模式隔离。默认使用已有的 W4S 基础权重和 Disco103。
- `python train_discorl.py baseline discorl=guided` 使用原始 64 个候选中的最高分轨迹。单模型评估使用普通 Town13 目录和独立时间戳，默认 39 个回合。Bench2Drive 子集、HR 辅助分析与配对方式另见 [本次研究](discorl_credit_results.md)。单模型命令不会复现研究集汇总。
- `python -m discorl.study prepare --profile guided --include-aux` 可在空研究目录准备同样的四种微调对照，随后依次使用下文的 train、eval、report。默认生成全新的研究路线清单。已固定的研究不得更换配置或结果目录。换规划器时先查看文末的接口和 [联合版本所需特征](discorl_credit_results.md#如何换用其他规划器)。

## Bench2Drive 子集

使用本地 Bench2Drive 0.0.4 的 Leaderboard 和 ScenarioRunner 跑同一批已发布权重。默认只选 44 条，`--count 22` 固定选择这批路线的前 22 条。运行指令会先核对清单、模型、已有分数和轨迹，完整的回合不会重跑。

```bash
python -m discorl.b2d
python -m discorl.b2d --report
```

默认读取 `/root/autodl-tmp/Bench2Drive-0.0.4` 和 `/root/CARLA_0.9.15`。新主机已有 CARLA，另从本地副本准备了 Bench2Drive 评估所需模块。若另设环境，可用 `--bench` 和 `--carla` 指定。Python 3.10 的路线解析兼容处理见研究报告。这个单独的入口使用 MAP 配置、四路 RGB、仿真器自车状态及导航路线，场景和评分由 Bench2Drive 执行。每条路线对照原模型、独立复跑和两次训练的四组权重，共 10 个回合。只计完整配对。只因场景生成失败统一剔除，所有正常的驾驶失败计分。

默认用 4 个 CARLA 进程，起始端口 34300、34310、34320、34330，各自还需端口加 1、2 和 6000。显存较小时用 `--workers 1`。默认目录是 `/root/autodl-tmp/HR-discorl/credit_1226/bench44`，选 22 条时为同级 `bench22`。若要独立复现，指定全新的 `--root`，续跑和汇总都使用同一目录。汇总只读回合，写入 `analysis`，无需启动 CARLA。单模型训练与 Town13 评测不依赖 Bench2Drive 代码。

## 旧版兼容入口

以下未指定 `discorl` 的单模型命令保持原来的训练目标、配置和目录。

在 `/root/HR` 使用已有的 `hr` 环境。默认用 World4Scorer 检验更新规则能否改变轨迹。训练直接从 HR 的 CARLA 采集回合，无需启动 Dreamer、另开 CARLA、运行外部仓库服务或加载世界模型权重。

```bash
cd /root/HR
conda activate hr
python train_discorl.py check
python train_discorl.py
```

`check` 加载真实模型和 Disco103，用合成的缓存特征做一次更新并检查梯度。它不会启动 CARLA 或写入训练目录。训练默认共 1000 轮，每轮 2 个 support 回合和 1 个 query 回合。先试一轮可执行 `python train_discorl.py --steps 1`，然后直接执行 `python train_discorl.py` 续训。`--steps` 是含断点的目标总轮数。也接受 HR 风格的 `--configs b2d`。

## 评测与对照

```bash
python train_discorl.py baseline
python train_discorl.py eval
```

两条命令按相同规则从 HR 的 Town13 `v2_eval` 选路。默认按 39 类轮转各取 1 条。`--episodes 1` 用于检查，`--episodes 0` 覆盖全部 390 条。`baseline` 使用未微调的生成器、相同的物理与路线先验以及零残差。`eval` 只恢复指定实验的策略权重。两者均采用贪心选模，无轨迹扰动或在线更新。HR 的近似场景和指标与官方 Bench2Drive 220 路线的 ScenarioRunner 评测口径不同。

| 要验证的因素 | 训练命令 | 含义 |
| --- | --- | --- |
| 联合微调 | `python train_discorl.py` | 更新生成头、公共 heads 和 Disco103 |
| 固定的已学规则 | `python train_discorl.py mode=frozen` | 仅固定 Disco103，其他更新和 query 采集预算相同 |
| 普通 actor-critic 对照 | `python train_discorl.py mode=ac` | 用截断优势的策略梯度替代已学的 π、y、z 目标，保留同一 critic、辅助预测和连续动作项 |
| 加入额外连续策略梯度 | `python train_discorl.py xy_cost=0.05 --logdir /root/hr_work/with_xy` | 默认该项为 0，以便单独观察 DiscoRL 对生成器的影响。两组均采样 XY，外层均对执行的联合动作求导 |

不同模式的默认目录是 `/root/autodl-tmp/HR-discorl/<planner>/<mode>`。例如，评测冻结规则组用 `python train_discorl.py eval mode=frozen`。自定义目录在评测时沿用 `--logdir`。改变基础权重、规则、相机、模式、控制器、温度等身份信息会拒绝不匹配的 checkpoint。改变训练超参数或训练路线需指定独立目录。若同时运行多个作业，使用互不重叠的 `port=...`，并预留显存。默认占用 34200、34201、34202 和 40200，不会抢占已有服务。

## 多模型配对试验

单模型训练和评测使用上面的短命令。需要统一比较原始模型、在线元学习、冻结规则和 actor-critic 时，可用独立入口。默认研究目录为 `/root/autodl-tmp/HR-discorl/paired`。每个试验使用独立目录，各命令都可加同一个 `--root 路径`。

```bash
python -m discorl.study prepare
python -m discorl.study train
python -m discorl.study eval
python -m discorl.study report
```

- `prepare` 在训练或看结果前写入 `plan.json` 与 `panel.json`，固定路线、背景交通、种子和比较对象。可加 `--exclude 既有路线审查.json --omit 201` 排除历史道路匹配和已调试路线。默认两个训练种子 1002、2003，每组 24 轮。切换适配器使用 `--planner myplanner`。只在准备时设置。
- `train` 顺序运行 3 种模式，各自断点续训。`traffic=mixed` 在每个城市的回合序列中交替使用原始训练流量和高密度流量，其他命令行默认 `traffic=standard`。原始训练流量请求 16 至 23 辆背景车与 4 至 8 名行人，高密度请求 32 至 39 辆车。真实生成数受道路和占位影响。
- `eval` 固定模型与文件摘要。同一路线随机排列 8 次运行，包含未微调模型和独立的重复运行。常规组从每个可选场景类型取 1 条，压力组另取动态或双向绕障场景，保持评测集原有的行人配置。可用 `--limit N` 按固定顺序指定前 N 个路线块，超出主评测后先扩充高密度组，再扩充常规组。`--workers 4` 可用 4 个 CARLA 进程并行，每条路线的所有模型由同一个进程运行，按序号轮转分配。可用 `--start N` 从指定序号起评测，`--port 34210` 改变首个端口，各组间隔 10。并行会显著增加 CPU、显存和内存占用，默认仍为 1。`--hours H` 在达到时长后完成手头回合再暂停。重启只补缺失回合。每条路线的原始记录和轨迹保存在 `results/<序号>/`，未完成的配对不计入汇总。若 HR 穷尽 5 次尝试仍无法生成主车或指定角色，`unavailable/<序号>.json` 会保留路线、模型、原因和运行摘要。后续同一路线的模型不再尝试。单独运行 `baseline` 或 `eval` 也会跳过此类生成失败，在 `unavailable.json` 记录原因。普通的驾驶失败仍然计分。
- `report` 输出 `analysis/{quality.json,episodes.csv,scores.csv,effects.csv,shadow.csv,specificity.csv}`。`effects.csv` 中名称带 `pct` 的差异以百分点计，同一路线先对训练种子取平均，再做道路分组的配对自助抽样。`shadow.csv` 是各策略在原始模型驾驶时相同观测上的轨迹变化，无法替代闭环表现。补充车流对照额外在同一批观测上按训练种子与冻结规则策略比较。`pair_switch` 表示最终选择不同，`pair_prior_switch` 表示先验首选不同，`pair_same_slot_xy_m` 固定原始模型选中槽位，`pair_selected_xy_m` 允许两种策略自行选择。`residual_switch` 只比较当前策略与自身先验的首选。`specificity.csv` 补充报告高密度、多交互或双冲突子集相对其余路线的收益差，按同一轮抽出的道路组计算两侧效果。这项探索性分析无法隔离流量与场景类型的影响。`python -m discorl.training_audit 研究目录` 另存训练回合、梯度和各组采集差异。

## 文件与依赖

| 位置 | 职责 |
| --- | --- |
| [训练配置](../configs/train_discorl.yaml) | 继承 `train_dreamer_remote`，只在私有副本选地图、传感器、渲染与元学习参数 |
| [World4Scorer 配置](../configs/agent/world4scorer.yaml) 和 [相机](../configs/agent/world4scorer/obs_configs/b2d.yaml) | 权重路径、路线权重、四相机外参和采样 |
| [环境](../discorl/environment.py) 和 [控制](../discorl/control.py) | 复用 HR 服务器、worker、场景、ValeoAction、Valeo 和 NAVSIM 控制器 |
| [适配器](../agent/world4scorer/adapter.py) | 观测、缓存、原生成层、固定评分器及可微候选效用 |
| [策略](../discorl/policy.py) 和 [采集](../discorl/rollout.py) | 选模与条件 XY 分布、完整回合、行为分布复核、评测轨迹 |
| [规则](../discorl/rule.py)、[学习器](../discorl/learner.py) 和 [断点](../discorl/checkpoint.py) | Disco103、内外层更新、状态隔离与恢复 |
| [交互检测](../discorl/traffic.py)、[评测清单](../discorl/panel.py)、[配对评测](../discorl/study.py) 与 [统计](../discorl/report.py) | 固定任务、观测回放、独立权重、场景配对、区间与缺失检查 |

测试环境已有 PyTorch 2.5.1+cu124、SciPy 1.14.1、Hydra 1.3.2、CARLA 0.9.15、Gym 0.23.1、timm 1.0.15、NumPy 1.26.4、einops、safetensors、dm_env 和 ml_collections。使用现有 HR 的 CARLA 安装和 `carla_runner` 账号。四路 RGB 需要开启渲染，默认使用 Epic 和离屏渲染。短测中 Low 在 Town03 加载时曾出现 Unreal 原生崩溃。这里没有调整世界模型训练的渲染设置。

模型路径为 `/root/autodl-tmp/HR-discorl/weights/w4s_b2d_route_tp_ep14_stripped.ckpt`，严格匹配 431 个键。如果保留了原始 B2D epoch 14 文件 `/root/autodl-tmp/w4s_b2d_route_tp_ep14.ckpt`，可执行 `python -m agent.world4scorer.prepare` 生成或核对安全加载的权重。它只支持摘要匹配的这个发布版本，不会覆盖其他文件。换机器时在 agent 配置中指定本地文件。更新规则位于 `discorl/core/checkpoint/disco_103.npz`。源码包包含后者，前者复用远端已有文件。常规 HR 训练与评估无需额外仓库，Bench2Drive 子集评测使用上方的本地评估模块。

## 一个回合的数据如何流动

1. 训练同一时刻只用一台 CARLA。默认以 3 轮为一个区块，按每城路线数的平方根取整分配，Town03、Town12、Town15 的区块比为 2∶5∶1，24 轮完成一轮地图调度。同城连续区块复用服务器。各分区按场景家族和类型交错采样，正常生成时同一轮次内不重复路线。`sampler=uniform` 可恢复按城市等权、分区内随机采样。每城先将共享路段的路线合并成组，再用固定种子整组划出约 20% 的 query 池，剩余为 support。默认按 1 m 重采样，两段同向路线连续 15 m 的对应点都在 2.5 m 内时将其连在一起。保留传递关系。`route_split=id` 可复现按唯一 ID 分组的对照。query 参与学习，不能作为最终验证集。评测固定用 Town13。
2. 复用 HR 的四个相机管理器，逐物理帧检查帧号和时间戳。World4Scorer 按前、后、左前、右前读入 1600×900 RGB，缩放至宽 1148 高 672，配合 13 维自车和导航输入。导航目标距车约 20 m，路线末端取终点。优先读显式转向指令，全为跟车道的稠密路线仅在标记的路口按进出切线估计转向。
3. 生成 64 条轨迹，每条 8 点，间隔 0.5 s。训练采样一个模式，再对该模式的 XY 增量采样高斯扰动。控制器接收这条实际采样的轨迹。HR 控制器按每次转向前视点和 2.5 秒目标速度窗口保守估计所需的最短前缀，判定不了时保留整条轨迹。似然只计入保留的 XY 增量，不修改控制器输入。HR 以 10 Hz 执行，最多跟踪 5 帧就重规划，提前终止则按实际帧数结算。默认 `controller=hr`，可在独立实验中显式选择 `controller=b2d` 的短时域 PID。
4. 每回合保留 T 个动作、T+1 个特征、实际行为 logits、候选均值、采样轨迹和真实奖励。更新前重算并核对坐标和行为分布。相机队列超时由独立 worker 恢复，只重启所用的 CARLA。未完成回合不进入学习或评测分数，评测最多从同场景重试两次。自然终止不自举，超时从同一回合的最后一帧自举。
5. support 依次更新快参数。重新用适应后的策略采集 query，通过内层更新反传至规则网络。仅在整轮完成后提交状态。外层损失、截断和局限见[设计检查](discorl_audit.md)。

## 读取结果和恢复

- `disc_run.json` 记录模型、相机、数据、优化参数与文件摘要。`latest.pt` 原子写入可训练权重、内外层优化器、EMA 目标头、归一化、慢 LSTM 和随机状态。不会复制或修改基础权重。目录带写锁。断点保留已完成轮次，CARLA 的内部场景不会逐位恢复。
- `cycles/0000001.json` 等文件给出各回合路线、角色、请求和实际任务、终止、回报分解、跟踪、梯度与参数变化。`support_metrics` 可拆开看每次内层更新。`mode_generator_grad` 和 `xy_generator_grad` 是同一生成头在裁剪和 Adam 之前的两项梯度范数，后者已乘 `xy_cost`。`generator_grad_cosine` 在任一侧零梯度时没有方向解释。
- `evaluation/baseline/<时间>/` 与 `evaluation/cycle_XXXXXXX/<时间>/` 独立保存 `run.json`、`route_*.json` 和 `summary.json`。轨迹中的 `plan` 为发给控制器的自车坐标轨迹，`pose`、`next_pose` 为真实世界位姿，`controls` 为每帧的油门、方向、刹车。`tracking_error_m` 对完整间隔比较第一点和实车位移。`mean_xy_shift` 比较全部候选均值与固定生成器。`residual_flip_rate` 仅比较同一批当前候选在加残差前后的首选。
- 控制器和策略均固定时比较各场景的完成率、失败类型、行驶里程和回报项。`collisions_per_100km` 按实际里程计算，极短行程不适合据此推断风险。缺少交互参与者的回合需单列审查。所有指定路线都有结果或生成失败记录后写汇总。`requested` 为指定路线数，`episodes` 为计分数，`skipped` 和 `scored_routes` 分别列出剔除和计分的 ID。若全部无法生成，完成度和成功率留空。单模型结果比较前检查计分 ID 是否一致。

## 接入新 planner

1. 在 `agent/<name>/adapter.py` 实现 [Planner](../discorl/planner.py)。设置 `modes=K`、`horizon=H`、`width=D`、`interval`。K 和 H 至少为 2，时间间隔需为 HR 物理步长的整数倍。只对需要微调的生成器参数开启梯度。保持推理态，避免 dropout 和 BN 漂移。
2. `encode(frame)` 返回带前导批维 1 的张量字典。可用字段有 `sensors`、`pose`、`frame`、`time`、`velocity`、`acceleration`、`route`、`junctions` 和只用于记录的 `episode`。位姿和路线是转换到右手系的世界坐标，速度和加速度也是世界向量，需按航向旋转到局部。图像是 HR 输出的 RGB。缓存冻结特征及随机 latent，确保相同权重在更新时可重建相同槽位。
3. `forward(cache)` 返回 `Plans(means, reference, prior, scene, candidates)`。维度依次是 `[N,K,H,3]`、`[N,K,H,3]`、`[N,K]`、`[N,D]`、`[N,K,D]`。轨迹取自车 x 前、y 左、yaw 弧度，第一点在一个 interval 后，单位为米。`reference` 是固定初始模型的同槽位预测。默认 `prior` 需要从当前轨迹到效用的可微路径。可冻结评分器参数，在评分时保留对坐标的导数。只有离散分类或黑盒打分时，适配器可显式声明 `sampled_credit = True`，通过采样模式的目标偏好与实际 XY 扰动建立梯度。该估计方差较大，只有合成小模型做过连通检查，World4Scorer 未启用。
4. 新建 `configs/agent/<name>.yaml`，按下例填入已有 HR 观测管理器和模型构造参数。为离线检查提供 `example_cache(batch_size)`。测试中的 [SmallPlanner](../discorl/tests/test_learning.py) 演示了不同 K、H、D 的学习接口，其合成特征不能直接用于驾驶。

```yaml
# @package agent.myplanner
defaults:
  - /agent/myplanner/obs_configs: b2d
  - _self_
entry_point: agent.myplanner.adapter:MyPlanner
kwargs:
  checkpoint: /path/to/base.pt
```

`configs/agent/myplanner/obs_configs/b2d.yaml` 顶部用 `# @package agent.myplanner.obs_configs`。当前桥接走 HR 原始传感器分支，避免加载 Dreamer 的 birdview 包装。要支持新的传感器种类，需要 HR 已有对应的观测管理器。

```bash
python train_discorl.py check planner=myplanner
python train_discorl.py planner=myplanner
```

跨模型验证时，先保留源实验的固定断点副本。目标实验使用独立目录和全新目标 planner 权重。`rule_from` 可读取 Disco103 的 npz、规则权重或本项目断点的 `meta_model`，只迁移更新规则。优化器、慢状态、目标头、轨迹权重、回合计数都从头初始化。后续恢复和评测保持同一来源文件。

```bash
python train_discorl.py planner=myplanner mode=frozen rule_from=/path/to/source.pt --logdir /root/hr_work/transfer
```

运行 `python -m discorl.audit_routes` 可复查路线划分。要额外筛查与已有片段缓存的几何重合，使用 `python -m discorl.audit_routes --cache /root/autodl-tmp/data/processed/routes.npz`。这只读路线文件，缓存不会进入训练。

离线回归使用 `python -m unittest discover -s discorl/tests -v`。真实闭环验证和方法边界见[设计检查与验证记录](discorl_audit.md)。
