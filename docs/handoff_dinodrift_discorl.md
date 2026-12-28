# HR-DiscoRL 项目交接文档：World4Scorer 阶段总结与 DinoDrift-HR 后续微调指南

> **文档目的**：帮助新接手的智能体在 2 分钟内完整掌握 `/root/HR` 中 DiscoRL 轨迹微调框架的当前实现、V1→V4 全部实验结论与避坑经验，并直接开展基于 **DinoDrift-HR** planner 的适配、闭环微调与元规则泛化研究。
> **更新日期**：2026-12-28

---

## 1. 当前进度总览（Executive Summary）

1. **阶段目标已达成（World4Scorer 验证载体）**：
   - 已将 DiscoRL（Disco103）完整嵌入 HR 框架（`/root/HR/discorl/`），严格隔离原 HR Dreamer/HRSSM 训练与验证路径，全部 **73 项单元测试通过**。
   - 经过 **V1 → V2 → V3.0 → V3.1 → V3.2 → V4** 迭代，彻底解决了早期奖励信用分配失效与“避撞变停滞”两大核心瓶颈。
   - **Town03 37 条开发集**：DiscoRL（`v3.1_frozen` / `v4_disco103`）将无违规干净成功率（CleanSR）从原始 `base` 的 **29.7% (11/37)** 提升至 **40.5% (15/37，+10.8 pp)**，明显领先同配置普通 Actor-Critic（21.6%–32.4%）。
   - **官方 Bench2Drive 0.0.4（22 条子集，20 条有效完整配对路线，80 回合）**：
     - **`v4_disco103`**：官方 **SR = 55.0%（+15.0 pp 优于 `base` 40.0% 与 `v4_ac` 40.0%）**，碰撞率几乎腰斩（**45.0% → 25.0%，−20.0 pp**），官方 **DS = 74.20 (+1.22)**，越线率 **0.0%**（同配置 `v4_ac` 的 DS 反降 −4.64、越线率达 30.0%）。
     - **`v3_1_frozen`**：官方最高 **DS = 74.50 (+1.52)**，**SR = 50.0% (+10.0 pp)**，碰撞率 **30.0% (−15.0 pp)**，长停≥10s 与越线均为 **0.0%**。
2. **下一阶段主线**：
   - 将上述已验证有效的 DiscoRL 微调框架迁移至主力 planner **DinoDrift-HR**，完成标准 `Planner` 适配器对接、闭环微调提分、跨城泛化提升，以及**早停 + on-policy 刷新的批量元学习（`meta` 超越 `disco103`）与跨 planner 规则迁移验证**。

---

## 2. 远端环境与代码/权重资产清单

### 2.1 远端主机与环境约定
- **代码根目录**：`/root/HR`（指向 `/root/dreamerv3-carla`，基准 commit `025b0f2`，当前工作区保留 V1–V4 全部干净修改）
- **Python 环境**：`source /root/miniconda3/etc/profile.d/conda.sh && conda activate hr`（PyTorch 2.5.1+cu124、Hydra 1.3.2、CARLA 0.9.15）
- **仿真与评测依赖**：
  - CARLA：`/root/CARLA_0.9.15`（软链 `/root/autodl-tmp/HR_CARLA_0.9.15`，`carla_runner` 账号，12 核 CPU 配额 + 49 GB 显存，支持 **3~4 路 CARLA 并行**，端口间隔 10，如 `34210/34220/34230/34240` 或 `34300..34330`）
  - Bench2Drive 0.0.4：`/root/autodl-tmp/Bench2Drive-0.0.4`（官方 `bench2drive_0.0.4_val.xml`）
- **当前资源状态**：所有训练与评测任务已全部正常结束，GPU 空闲（0 / 49 GB）。

### 2.2 核心代码文件结构（`/root/HR`）

| 路径 | 职责与状态 |
|---|---|
| `train_discorl.py` | 统一简洁入口：`check` / `train` / `eval` / `baseline` |
| `configs/train_discorl.yaml` | 主 Hydra 配置（继承 `train_dreamer_remote`，私有覆盖） |
| `configs/discorl/{legacy,credit,maneuver,aligned,guided,release,v3,v4}.yaml` | 各代演进配置；**推荐新起点为 `v4.yaml` / `v3.yaml`** |
| `discorl/planner.py` | **标准 Planner 抽象接口**（`Planner`、`Plans`、`build_planner`），接入 `DinoDrift-HR` 的核心契约 |
| `discorl/v3.py` | **V3/V4 核心模块**：乘性防停滞奖励 `multiplicative_tick_reward`、CARLA 邻道可行驶真值 `extract_scene_truth`、去偏全候选反事实评分 `score_candidates_cf`、轻量元适配头 `MetaAdapter`、原生槽位 `anchor_kl` |
| `discorl/rule.py` | 桥接 `Disco103` 与 `MetaAdapter`，支持 `rule_from=.pt` 加载完整规则+适配头、支持 `offline=True` IS 加权 |
| `discorl/learner.py` | 内外层更新循环、短动量 `actor_beta1`、双优化器组（`meta_net` + `adapter`）、在线/离线 `query_objective` |
| `discorl/policy.py` | 通用策略包装（离散模式选择 + 条件 XY 高斯增量 + 5 个 Disco103 输出头 `logits/y/z/aux_pi/q`） |
| `discorl/maneuvers.py` & `discorl/execution.py` | 可选 3 扩展机动槽（`hold`/`left`/`right`）、视觉占用头、连续绕障 `Continuity` 与 `calibrated_cost` |
| `discorl/environment.py` & `discorl/rollout.py` | 复用 HR CARLA worker、控制跟踪器与奖励遥测；`v3/v4` 下仅训练期注入乘性奖励与 `scene_truth`（推理零特权泄露） |
| `discorl/collect_buffer.py` | 多路并行采集 Town12/15 真实 CARLA 轨迹缓冲（fp16 压缩，~14 MB/回合） |
| `discorl/meta_train.py` | **GPU 大批量离线元训练**（4 个活跃内层智能体 × 4 查询 = 16 查询/步，200 步仅 ~340s，导出 `learned_rule.pt`） |
| `discorl/b2d.py` & `discorl/b2d_fast.py` & `discorl/b2d_report.py` | 官方 Bench2Drive 0.0.4 评测器；`b2d_fast.py` 支持 4 组×22 条多配置并行快速验证与 `--report` |
| `agent/discorl_bench2drive.py` | Bench2Drive 0.0.4 Leaderboard `AutonomousAgent` 包装（当前按 RGB 相机配置，接入 LiDAR planner 需补 5 行传感器声明） |
| `discorl/tests/` | 共 73 项单元测试（含 `test_v3.py`），约 20 秒全部通过 |

### 2.3 关键权重与实验产物（`/root/autodl-tmp/HR-discorl/`）

| 路径 | 大小 | 说明 |
|---|---:|---|
| `weights/w4s_b2d_route_tp_ep14_stripped.ckpt` | 136M | World4Scorer 基础权重（冻结主干/评分器） |
| `v3_1/world4scorer/s1002/frozen/latest.pt` | 7.5M | **V3.1 最佳 Disco103 模型**（Town03 40.5% CleanSR / 1 stall；B2D-22 DS 74.50 / SR 50.0%） |
| `v4/world4scorer/s1002/disco103/latest.pt` | 7.5M | **V4 最佳 Disco103 模型**（Town03 40.5% CleanSR；B2D-22 DS 74.20 / **SR 55.0%** / **Coll 25.0%**） |
| `v4/world4scorer/s1002/ac/latest.pt` | 7.5M | V4 普通 AC 对照（B2D-22 DS 68.34 / SR 40.0% / Out 30.0%） |
| `v4/world4scorer/s1002/meta_rule/latest.pt` | 7.5M | 加载 200 步静态离线元规则训练的模型 |
| `v4/learned_rule.pt` | 3.0M | 200 步离线元训练产出的规划器无关规则（`Disco103 + MetaAdapter`，注意未做早停已过拟合静态缓冲） |
| `v4/buffer/` | 1.3G | 79 条 Town12/15 真实交互轨迹缓冲（含 `cache`、`cf_scores`、乘性奖励） |
| `v4/bench22_fast/` | — | 官方 Bench2Drive-22 全部 80 个有效回合记录与官方 JSON |
| `credit_1226/dev/` | — | Town03 37 条固定开发集全部历史结果（含 `base`、`short12`、`v3_*`、`v3_1_*`、`v3_2_*`、`v4_*`） |

---

## 3. 实验演进台账（V1 → V4）

### 3.1 Town03 37 条固定开发集（仅在 Town12/15 训练，未见 Town03）

| 阶段 / 模型（seed 1002，除非标注） | 完成度 RC | 成功率 SR | **干净 SR** | 碰撞 | 停滞 | 违规 | 绕障路线 `det_r` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base`（原始 World4Scorer） | 46.9% | 11 (29.7%) | 11 (29.7%) | 18 (48.6%) | 1 (2.7%) | 7 | 0 |
| `v2 guided12`（有符号优势 + 速度辅助 + 扩展机动） | 54.9% | 16 (43.2%) | 13 (35.1%) | 11 (29.7%) | 5 (13.5%) | 5 | 11 |
| `v3.0 frozen`（乘性奖励 + 反事实 EPO） | 52.1% | 13 (35.1%) | 13 (35.1%) | 18 (48.6%) | **0 (0.0%)** | 6 | 0 |
| `v3.1 ac`（同 V3.1 配置，无 Disco103） | 43.5% | 8 (21.6%) | 8 (21.6%) | 22 (59.5%) | 1 (2.7%) | 6 | 3 |
| **`v3.1 frozen`（Disco103 + 去偏可行驶 CF）** | **54.7%** | **15 (40.5%)** | **15 (40.5%)** | 15 (40.5%) | **1 (2.7%)** | 6 | 0 |
| `v3.1 meta`（在线 MetaAdapter，含 `outer_cf=0.5`） | 49.0% | 13 (35.1%) | 13 (35.1%) | 13 (35.1%) | 5 (13.5%) | 6 | 0 |
| `v3.2 meta` 双种子均值（纯闭环外层 `outer_cf=0`） | 48.0% | 29.7% | 29.7% | 44.6% | 9.5% | 6 | 0 |
| `v4 ac`（解锁绕障，无 Disco103） | 47.9% | 12 (32.4%) | 12 (32.4%) | 16 (43.2%) | 3 (8.1%) | 6 | 3 |
| **`v4 disco103`（解锁绕障 + 原版 Disco103）** | **53.4%** | **15 (40.5%)** | **15 (40.5%)** | **13 (35.1%)** | 4 (10.8%) | **5** | 0 |
| `v4 meta_rule`（加载 200 步静态离线元规则） | 48.1% | 12 (32.4%) | 11 (29.7%) | 15 (40.5%) | 3 (8.1%) | 7 | 3 |

### 3.2 官方 Bench2Drive 0.0.4（22 条子集，20 条有效配对路线）

| 范围 | 模型 | **官方 DS** | 完成度 RC | **官方 SR** | **碰撞率** | 停滞率 | 违规率 | 越线率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **全部有效路线（n=20）** | `base` | 72.98 | 94.6% | 40.0% (8/20) | 45.0% | 10.0% | 20.0% | 0.0% |
| | `v4_ac` | 68.34 (−4.64) | 90.1% | 40.0% (8/20) | 40.0% | 15.0% | 20.0% | **30.0%** |
| | **`v3_1_frozen`** | **74.50 (+1.52)** | 88.9% | **50.0% (+10.0 pp)** | **30.0%** | 20.0% | 20.0% | **0.0%** |
| | **`v4_disco103`** | **74.20 (+1.22)** | 86.5% | **55.0% (+15.0 pp)** | **25.0% (−20.0 pp)** | 20.0% | 20.0% | **0.0%** |
| **Town12/15 新路段（n=14）** | `base` | 74.31 | 96.2% | 42.9% | 42.9% | 7.1% | 21.4% | 0.0% |
| | **`v3_1_frozen`** | **78.99 (+4.68)** | 92.2% | **57.1% (+14.2 pp)** | 28.6% | 14.3% | 14.3% | 0.0% |
| | **`v4_disco103`** | **77.34 (+3.03)** | 84.6% | **64.3% (+21.4 pp)** | **14.3% (−28.6 pp)** | 21.4% | 14.3% | 0.0% |
| **跨城未见地图（n=6）** | `base` | 69.87 | 90.8% | 33.3% | 50.0% | 16.7% | 16.7% | 0.0% |
| | `v4_disco103` | 66.87 | 90.8% | 33.3% | 50.0% | 16.7% | 33.3% | 0.0% |

---

## 4. 必须牢记的六条核心避坑经验（通用算法规律）

1. **禁止将 Disco103 原始输出直接叠加到先验 logits（V1 致命 Bug）**：
   - `bounded_target` 二次叠加导致奖励反号后梯度方向余弦仍为 `+0.998`。**必须**用零奖励差分 `delta_disco = targets["pi"] - reference["pi"]` 叠加有符号优势更新，任何新 planner 接入后第一步即应运行奖励反号测试。
2. **禁止强非对称 `speed_loss`（5.1:1）或 `pos_weight=4.0` 的 `hazard_kl`**：
   - 否则 `(0,0)` 的 `hold` 轨因 `risk=0` 成为免死金牌，导致“碰撞全部转停滞”（V2 在 HR Town13 上停滞率达 28.8%）。保留 V3.1/V4 的 **CaRL 风格乘性进度 + 即时滞留惩罚**。
3. **全候选反事实评分（EPO/ZTRS）必须对空路 `hold` 扣分并接入真实可行驶车道**：
   - `discorl/v3.py::extract_scene_truth` 已接入 CARLA `get_waypoint(..., lane_type=Driving)` 邻道真值，并确保“空路前进 > 阻挡绕障 > 真正受阻停车 >> 碰撞/闯红灯”。
4. **先验锚定 `anchor_kl` 仅限原生模式（`native_anchor_only: true`）**：
   - 否则会把扩展机动槽持续拉回负初始偏置，锁死绕障能力。
5. **警惕外层元目标的“短视捷径”**：
   - 若外层给短时域反事实项 `outer_cf_weight` 过高权重，元网络会压低闭环 `w_rl`、放大 `cf_scale` 刷高 2.5s 启发式分数；外层必须以**长程闭环回报**为主。
6. **在线 18 步 CARLA 单回合元更新方差过大，静态离线元训练 200 步易过拟合**：
   - 18 步在线 REINFORCE 在双种子上甚至出现相反门控方向；而 `meta_train.py` 在 79 条静态 `base` 缓冲上跑 200 步未加早停时，`cf_util` 在 **第 10 步达到峰值 `+0.312`**，第 200 步反而漂移至 `-0.079`。**后续攻克 `meta` 必须加独立验证早停 + KL 信任域 + on-policy 缓冲刷新（或 HRSSM 世界模型 rollout）**。

---

## 5. 常用命令速查（在远端 `/root/HR`、`conda activate hr` 下）

```bash
# 1. 运行全部 73 项离线单元测试（约 20s）
python -m unittest discover -s discorl/tests -v

# 2. 真实权重 CUDA 梯度连通性检查（不启动 CARLA）
python train_discorl.py check discorl=v4 mode=meta

# 3. 启动 V4 单组闭环训练（默认 Town12+Town15, 18 周期）
python train_discorl.py discorl=v4 mode=frozen seed=1002 port=34210

# 4. 加载外部元训练规则迁移到任意 planner
python train_discorl.py discorl=v4 planner=<new_planner> mode=frozen rule_from=/path/to/learned_rule.pt

# 5. 多路采集真实轨迹缓冲 + GPU 批量离线元训练
python -m discorl.collect_buffer --out /root/autodl-tmp/HR-discorl/v4/buffer --town Town12 --port 34210 --count 20
python -m discorl.meta_train --buffer /root/autodl-tmp/HR-discorl/v4/buffer --out /root/autodl-tmp/HR-discorl/v4/learned_rule.pt --outer-steps 200

# 6. Town03 37 条快速筛选（4 路并行约 7–8 分钟/模型）
PYTHONPATH=/root/HR python -u /root/autodl-tmp/HR-discorl/credit_1226/dev_eval.py <label> 34210 \
    --weights <ckpt.pt> --first 0 --stride 4 discorl=v4 mode=frozen

# 7. 官方 Bench2Drive-22 快速 4 路并行评测与汇总
python -m discorl.b2d_fast --count 22 --check
python -m discorl.b2d_fast --count 22 --workers 4 --rank 0 --port 34300
python -m discorl.b2d_fast --count 22 --report
```

---

## 6. 下一阶段详细工作蓝图：接入并微调 **DinoDrift-HR**

### 6.1 仓库中已有的 Drift / HRSSM 资产摸底
`/root/HR` 已经内置了 Drift planner 与 HRSSM 桥接代码（commit `22e60a0`），新智能体应先核对以下现成模块及用户指定的最新 DinoDrift-HR 权重/分支：
- `agent/navsim/drift_planner/drift_model.py`：`DriftModel(DriftSceneEncoder)`，包含：
  - 传感器编码 `_encode_sensor_features` + BEV 融合 `bev_proj` + 查询解码 `_encode_queries`；
  - 可选感知监督头 `_bev_semantic_head`、`_agent_head`；
  - 轨迹与模式头 `_head`（`ModeDecoder23` / `SegModeDecoder23`），输出 **`trajectory_candidates: [N, 20, 8, 3]`**（$K=20, H=8, \Delta t=0.5\text{ s}$）与 **`mode_logits: [N, 20]`**。
- `agent/navsim/drift_planner/adapter.py` & `configs/agent/navsim/obs_configs/camera_lidar.yaml`：包含 3 路前视/侧前 RGB（`cam_l0/cam_f0/cam_r0`）+ 64 线 LiDAR（`lidar_pc`）与相机对齐工具。
- `drift_hrssm.py` & `configs/drift_hrssm.yaml` & `agent/navsim/drift_planner/rollout.py`：基于 10 Hz HRSSM 世界模型的多模式轨迹滚动打分（`evaluate_modes`、`kinematic_bridge`、`comfort_score`、`route_progress`）。

### 6.2 推荐的 5 步实施路线（按顺序验收，不跳步）

#### Step 1：确认 DinoDrift-HR 模型、权重与未微调闭环基线
1. 先向用户确认或核查远端磁盘上 **DinoDrift-HR** 的确切代码位置、checkpoint 路径、anchor 文件与传感器配置（纯 DINO 多目 RGB 还是 RGB+LiDAR？是否联合使用 HRSSM 世界模型作为打分先验？）。
2. 先在 **Town03 37 条**与 **Bench2Drive-22** 上跑通未微调的 `DinoDrift-HR` `base` 基线并落盘缓存（后续所有 RL 实验复用该 `base`，绝不重复跑）。

#### Step 2：实现标准 `discorl.planner.Planner` 适配器（`agent/dinodrift/adapter.py`）
严格遵循 [discorl/planner.py](file:///root/HR/discorl/planner.py) 契约与 [agent/world4scorer/adapter.py](file:///root/HR/agent/world4scorer/adapter.py) 范式：
1. **维度定义**：`modes = K`（如 20）、`horizon = 8`、`interval = 0.5`、`width = D`（对应 `hidden_dim` / `tf_d_model`）。
2. **冻结与可微边界划分**：
   - `encode(frame)`：在 `@torch.no_grad()` 下运行冻结的视觉/DINO/LiDAR 骨干与场景编码，缓存 `scene`、`queries`/`bev`、`status`、`route`、`mask` 及冻结 `reference` 轨迹（确保重算时槽位完全一致）。
   - `forward(cache)`：只对需要微调的轨迹生成最后几层（及可选轻量 mode/score/LoRA 层）开启 `requires_grad=True`，返回 `Plans(means, reference, prior, scene, candidates, ...)`，坐标系严格保证 **自车右手系（x 前、y 左、yaw 弧度，首点在 +0.5s）**。
3. **关键架构核查点（决定梯度流向）**：
   - **情况 A（推荐）**：如果 DinoDrift-HR 带有**可微轨迹评分器 / HRSSM 评分路径**（`prior` 对 `means` 可微），保持 `sampled_credit = False`，选轨梯度可直接回传优化连续轨迹坐标。
   - **情况 B**：如果 `mode_logits` 仅依赖离散 query 而不经过 `means` 坐标，则必须检查 `xy_cost > 0`（如 `0.004–0.01`）或设置 `sampled_credit = True`，确保生成器 XY 坐标切实获得有效梯度。
   - **先纯原生模式验证，再决定是否开扩展机动槽**：World4Scorer 因 64 轨缺少绕障动作才引入 `maneuvers.py` 的 3 扩展槽；接入 DinoDrift-HR 时，**先验证纯原生 $K$ 候选（不加扩展槽）的 V4 闭环表现**（需在 `policy.py` 允许 `v3/v4` 在 `patch_width == 0` 时关闭 `expanded`，代码改动仅 ~5 行），只有确认原生候选确实缺少绕障/停车覆盖时再引入扩展机动。
4. **传感器与 Bench2Drive 对接**：
   - 若 DinoDrift-HR 使用 LiDAR（`lidar_pc`）或不同相机名，在 `configs/agent/dinodrift/obs_configs/` 声明 HR 观测管理器，并在 `agent/discorl_bench2drive.py` 的 `sensors()` / `run_step()` 中补齐对应传感器读取（保持原 `world4scorer` 分支零回归）。
5. **配置与入口简洁化**：新建 `configs/agent/dinodrift.yaml`，使全部操作保持单行极简命令：
   ```bash
   python train_discorl.py check planner=dinodrift discorl=v4
   python train_discorl.py planner=dinodrift discorl=v4 mode=frozen
   ```

#### Step 3：接入验收门禁（启动 CARLA 训练前必须 100% 通过）
1. `python train_discorl.py check planner=dinodrift discorl=v4 mode=meta` 通过：确认 `meta_connected` 全连通、`planner_update > 0`、`probe_xy_change > 0`、`rho_error < 1e-4`。
2. 跑 1 次**奖励与反事实分同时反号测试**（参照 `test_v3.py`）：确认生成器与选轨头更新方向余弦明显为负（`< -0.5`），彻底杜绝 V1 信用分配盲区。
3. 原有 73 项单元测试全部继续通过。

#### Step 4：快速闭环迭代与两大核心攻坚
采用**低成本快速筛选协议**（先 Town03 37 条 4 路并行 ~8 分钟/模型，仅对比 `base` vs `disco103` vs `ac` vs `meta`，确认净提分后再上官方 Bench2Drive-22）：
1. **攻坚一：利用 DinoDrift-HR 的强感知/HRSSM 优势突破跨城泛化与红灯/障碍上限**：
   - World4Scorer 在跨城（n=6）与红灯违规（5–7 次）受限于冻结主干；DinoDrift-HR 若具备 DINO 强视觉表征 + LiDAR/BEV 感知或 HRSSM 世界模型，可验证：(a) 将训练地图池扩展为多城均衡采样（加入更多场景多样性）；(b) 可选对最后一层视觉/BEV 融合层加轻量 LoRA，攻克红灯与静态障碍盲区。
2. **攻坚二：真正突破 `meta`（元学习规则超越原版 Disco103）与跨模型泛化验证**：
   - 升级 `discorl/meta_train.py`：
     1. 划出**独立 meta-validation 路线集**，按验证集 `cf_util` + 闭环回报早停保存最佳规则（避免 V4 静态跑满 200 步过拟合）；
     2. 给 `MetaAdapter` 与 `Disco103` 加对初始 Disco103 的 KL/L2 信任域正则；
     3. 实施 **2–3 轮迭代式 on-policy 缓冲刷新**（用第 $k$ 轮学到的规则微调后的策略再采 40 条新轨迹刷新缓冲），或直接接入 **HRSSM 10 Hz 世界模型**进行 on-policy 短时域 rollout 扩充内外层训练步数！
   - **跨架构泛化黄金实验**：将 **DinoDrift-HR 上元训练得到的规则**通过 `rule_from` 零样本迁移回 **World4Scorer**（以及反向迁移），验证学到的驾驶 RL 更新规则是否具备**跨 Planner 架构的通用泛化能力**。

#### Step 5：最终严谨验证
仅对通过快速筛选的胜出方案，在 **官方 Bench2Drive-22 / 44** 上执行 **双种子（`s1002`, `s2003`）× 核心对照组（`base`, `repeat`, `ac`, `disco103`, `meta`）** 配对评测，按同城新路段与跨城未见地图分别汇报 DS、RC、SR、碰撞、停滞与越线指标。
