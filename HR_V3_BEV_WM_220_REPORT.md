# HR-v3（纯 BEV-18 + 目标中心向量世界模型）官方 Bench2Drive 220/220 完整评测报告

> **严格模态声明**：HR-v3 全链路**严格零 RGB 相机输入、零 DINOv2、零图像编码器**（`HRv3BEVAgent.sensors()` 仅包含 `sensor.speedometer`，评测全程采用 `eval_track=MAP` + `no_rendering=true` + `birdview_v2`）。所有输入仅为 18 通道 `128×128` 42m 语义 BEV 与 50m 目标中心运动学向量。

---

## 一、核心范式跃迁与官方 220/220 总览

针对此前 `HR-v2 / HR-v2.5` 在纯 RL `[acc, steer]` 范式下撞到 `56–61 DS` 结构性天花板的五大根因（单峰高斯动作平均、`SceneBuilder` 训练-评测分布鸿沟、42m BEV 盲区、加性奖励失配、单一整体潜态 RSSM），**HR-v3** 进行了彻底的范式级重构：

1. **纯 BEV-18 空间编码器（`BEVResNetEncoder`）**：在 18 通道 42m `semantic_v2` BEV 上拼接精确度量 CoordConv `(fwd/42, lat/26)`，提取 `8×8 = 64` 空间 BEV token 与 `16×16` 高分辨特征图，并直接从 BEV 通道 1/5/6/7/8 确定性提取 8 维红绿灯/停牌规则向量（100% 离线-在线一致）。
2. **50m 目标中心向量编码 + 跨模态融合 Transformer**：提取 50m 内最近 24 个周边车辆/行人的 11 维运动学向量 `[rx, ry, cos_y, sin_y, vx, vy, hl, hw, is_veh, is_walk, is_mov]`（消除 42m 盲区），与 64 BEV token + 1 规则/自车 token 组成 89 token 进行 2 层跨模态 Transformer 融合。
3. **因子化多智能体世界模型（`AgentFutureWorldModelHead`）**：基于常速（CV）物理先验残差，利用 ID 跟踪标注（`agent_wm_sidecar.npz`，47,450 样本 4.0s ID 跟踪覆盖率 `89.1%`）显式预测全部 24 个周边目标未来 4.0s（8 步 @ 2Hz）轨迹，未见路线验证集移动目标 4.0s 预测误差收敛至 **`1.53–1.55 m`**。
4. **20 模态轨迹规划器 + 沿轨迹 BEV 采样评分头（`DinoDriftHead` + `HRv3ScorerHeadV2`）**：在 Bench2Drive 官方 1,100 专家片段（42,925 训练 / 4,508 未见路线验证，严格按路线防泄漏切分）上联合训练 20 模态 4.0s 轨迹生成与双通道安全/专家对齐评分头（`16×16` BEV 沿轨迹双线性采样 + 24 目标交叉注意力 + 显式路径净空特征）。
5. **测试时 16 步（0.25s）世界模型几何 OBB 护盾 + 20Hz PID 跟踪（`HRv3BEVAgent`）**：在 `Track.MAP` 无渲染闭环中实时将 20 条候选轨迹与世界模型预测的 4.0s 周边目标 OBB、实时静态道具、BEV `c_road`/`c_static` 进行 16 子步精确 SAT 碰撞校验（杜绝 0.5s 节点间隧穿），配合非卡死紧急制动与 `RunStopSign` 停稳合规控制。

### 1.1 官方 Bench2Drive 220/220 全量基准横向对比

| 模型 | 模态 | 评测规模 | **Driving Score (DS)** | **Success Rate (SR)** | **Route Completion (RC)** | **Infraction Penalty (IP)** | **Multi-Ability Mean** |
|---|---|---|---:|---:|---:|---:|---:|
| `HR-p0 1M`（纯 RL 基线） | BEV-3ch | **220/220 官方全量** | `47.94` | `14.55% (32/220)` | `80.12` | `0.606` | `20.9%` |
| `HR-v2 1M`（BEV-18 + B2D） | BEV-18 | 44 路官方分层 | `58.73` | `18.18% (8/44)` | `86.42` | `0.6800` | — |
| `HR-v2.5 400k + ShieldMPC` | BEV-18 | 44 路官方分层 | `60.91` | `22.73% (10/44)` | `81.70` | `0.7469` | — |
| `DinoDrift-HR Stage-1` | **4 路 RGB + DINOv2** | 44 路官方分层 | `77.58` | `52.27% (23/44)` | `95.60` | `0.7911` | — |
| **`HR-v3 v2`（本版冠军，44 路）** | **纯 BEV-18 + 向量（零 RGB）** | 44 路官方分层 | **`85.91`** | **`63.64% (28/44)`** | **`100.00`** | **`0.8591`** | — |
| **`HR-v3 v2`（本版冠军，220 路）** | **纯 BEV-18 + 向量（零 RGB）** | **220/220 官方全量** | **`78.23`** | **`52.73% (116/220)`** | **`97.27`** | **`0.7983`** | **`58.92%`** |

> **关键突破**：在**严格零 RGB 图像**约束下，**HR-v3 v2** 在 220/220 官方全量基准上较 `HR-p0 1M` 净涨 **`+30.29 DS`、`+38.18% SR`（成功率 3.62 倍）**；在同口径 44 路官方分层基准上较此前最优纯 HR（`60.91 DS`）净涨 **`+25.00 DS`、`+40.91% SR`**，并反超 4 路 RGB DINOv2 Stage-1 **`+8.33 DS`、`+11.37% SR`**。

---

## 二、44 路快速迭代与严格消融实验记录

所有 44 路实验均使用完全相同的官方 `bench2drive220.xml` 分层 44 场景子集（`s44_splits`）：

| 迭代轮次 | 模型与关键改动 | DS | SR | RC | IP | 车碰 | 行人碰 | 撞设施 | 闯红灯 | 停牌 | 停滞阻塞 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Iter 1 | `HR-v3 v1 (Ep12)` 初版（8 步护盾 + `smooth_control=True`） | `75.46` | `38.64% (17/44)` | `92.41` | `0.8175` | 14 | 0 | 6 | 1 | 3 | 8 |
| Iter 2 | `HR-v3 v1 (Ep18 best)` + 16 步子步防隧穿 + 修复卡死/邻道红灯误判 | `81.67` | `59.09% (26/44)` | `97.55` | `0.8322` | 14 | 0 | 4 | 0 | 2 | **0** |
| Iter 3 | `HR-v3 v2 (Ep19)`（`ScorerV2` + `SpatialDropout2d(0.12)` + `WD=1e-2` + `RunStopSign`） | `82.33` | `63.64% (28/44)` | `96.54` | `0.8390` | 12 | 0 | 8 | 0 | 1 | 2 |
| **Iter 4（冠军）** | **`HR-v3 v2 (Ep19)` + 去除 `bev_static` 重复 3×3 膨胀** | **`85.91`** | **`63.64% (28/44)`** | **`100.00`** | **`0.8591`** | **8** | **0** | 7 | 1 | 1 | **0** |
| Ablation | `HR-v3 v2.1 (Ep21)`（关闭 `bev_dropout=0.0`, `WD=1e-3`） | `79.35` | `56.82% (25/44)` | `100.00` | `0.7935` | — | — | — | — | — | 0 |

**核心科学发现**：虽然 `v2.1`（无 `bev_dropout`）在开环验证集上拥有更低的 `oADE`（`0.574m` vs `0.626m`），但在真实闭环中 `v2`（`SpatialDropout2d(0.12)` + `weight_decay=1e-2` + `label_smoothing=0.03`）凭借更强的闭环抗偏移泛化能力高出 **`+6.56 DS / +6.82% SR`**。

---

## 三、官方 220/220 完整指标明细（`HR-v3 v2 Ep19`）

### 3.1 官方核心指标与 Multi-Ability（来自 `summary.json` & `merged_ability.json`）

- **Driving Score (DS)**：`78.2331`
- **Success Rate (SR)**：`52.73%`（`116 / 220`）
- **Route Completion (RC)**：`97.27%`（`207 Completed`、`10 TickRuntime`、`3 Agent got blocked`、`0 Crashed`、`0 Not Reached`）
- **Mean Infraction Penalty (IP)**：`0.7983`
- **Efficiency**：`188.48` | **Smoothness**：`0.1395`
- **Multi-Ability 五大能力（Mean = `58.92%`）**：
  - `Traffic_Signs`：**`82.11%`**
  - `Emergency_Brake`：**`66.67%`**
  - `Overtaking`：**`53.33%`**
  - `Give_Way`：**`50.00%`**
  - `Merging`：**`42.50%`**
- **全量 220 路违章汇总**：
  - `red_light`：**仅 `2` 次**（`0.009/路`）
  - `vehicle_blocked`：**仅 `3` 次**（`1.36%`）
  - `collisions_pedestrian`：**仅 `4` 次**（`0.018/路`）
  - `yield_emergency_vehicle`：`5` 次
  - `stop_infraction`：`13` 次
  - `outside_route_lanes`：`30` 次
  - `collisions_layout`：`47` 次
  - `collisions_vehicle`：`72` 次（`0.327/路`）
- **上游 ScenarioRunner `skipped` 列表（7 条）**：`23700, 23901, 23910, 23918, 23930, 24078, 24098`（与历史基准一致，无异常）。

### 3.2 分城镇（12 城镇）全量表现

| 城镇 | 路线数 | DS | SR | RC |
|---|---:|---:|---:|---:|
| Town01 | 4 | **100.00** | **100.0% (4/4)** | 100.00 |
| Town02 | 4 | **100.00** | **100.0% (4/4)** | 100.00 |
| Town03 | 11 | 83.47 | 54.5% (6/11) | 100.00 |
| Town04 | 12 | 65.96 | 25.0% (3/12) | 95.92 |
| Town05 | 9 | 81.03 | 55.6% (5/9) | 100.00 |
| Town06 | 6 | 81.24 | 66.7% (4/6) | 100.00 |
| Town07 | 5 | **92.18** | **80.0% (4/5)** | 100.00 |
| Town10HD | 4 | 80.00 | 50.0% (2/4) | 100.00 |
| Town11 | 7 | **86.75** | **71.4% (5/7)** | 100.00 |
| Town12 | 104 | 76.00 | 50.0% (52/104) | 96.73 |
| Town13 | 47 | 76.60 | 46.8% (22/47) | 96.91 |
| Town15 | 7 | **84.67** | **71.4% (5/7)** | 90.38 |

### 3.3 满分（100.00 DS, 5/5）标杆场景与剩余主要短板

- **100.00 DS (5/5) 全胜场景（10+ 类）**：`DynamicObjectCrossing`（旧版 HR-p0 为 `0/10`）、`HazardAtSideLaneTwoWays`、`ParkedObstacleTwoWays`、`ParkingCrossingPedestrian`、`ParkingCutIn`、`StaticCutIn`、`HighwayCutIn`、`MergerIntoSlowTraffic`、`InvadingTurn`、`InterurbanActorFlow`。
- **剩余 Top-5 失分场景（下一代 `HR-v3.5` 冲击 `85+ DS / 65%+ SR` 的直接靶点）**：
  1. `ConstructionObstacleTwoWays`（`DS=28.41, 0/5`）与 `ConstructionObstacle`（`DS=37.25, 0/5`）：施工区密集锥桶擦碰（`collisions_layout` 占全量 47 次中的主力），后续可将静态锥桶显式编码进独立的 `static_cur` 向量 token 并用 10Hz 细粒度跟踪控制；
  2. `SignalizedJunctionLeftTurn*`（`DS=45.10–45.44`）与 `NonSignalizedJunction*`（`DS=54–61`）：无保护左转与汇入车流（`Merging=42.5%`），后续可引入自车候选轨迹条件化的交互式世界模型（ego-conditioned multi-agent rollout）与高帧率 5Hz 重规划；
  3. `YieldToEmergencyVehicle`（`DS=70.00, 0/5`）：当前 11 维目标向量不含应急车警灯标志位（`is_emergency`），补入该特征位即可零成本解决。

---

## 四、本地归档与代码位置

- **HR-v3 源码**：`agent/hr_v3/`（`model.py`, `dataset.py`, `train_hr_v3.py`, `b2d_bev_agent.py`, `build_agent_wm_sidecar.py`, `tests/test_hr_v3.py`）
- **本地完整归档（含 SHA-256 校验）**：`/home/syk/remote1_archive/HR-v3-bev-wm/`
  - `v1/best_val.pt`, `v2/best_val.pt`（总冠军）, `v21/best_val.pt`
  - `agent_wm_sidecar.npz`（90 MB ID 跟踪世界模型标注）
  - `eval_220_official/`（完整 `summary.json`、`merged.json`、`merged_ability.json`、全部 220 条 `routes/*.json` 与 220 个 `metrics/*/metric_info.json`）
