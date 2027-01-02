# World-Model Distilled Scorer 研究总结与智能体交接报告

**最终定型模型：`V4-HD 独立纯三项（V4_three / independent_safety.ckpt）`**
**报告生成时间**：2027-01-02 20:10 (+08:00)
**当前项目状态**：已完成全部模型迭代（V4 → V5 → V6）、开环消融、44 路三机同配对闭环对比及**官方全量 Bench2Drive 0.0.4 220 路闭环评测（440/440 零崩溃）**；最终模型已锁定，所有机器 GPU 已释放，代码已整理并推送至远程 `origin/HR` 分支。

---

## 0. 智能体快速交接卡片（Agent Handoff TL;DR）

> 供后续接手的智能体在 60 秒内掌握全部资产、状态、协议与待办，避免重复探索。

### 0.1 最终锁定资产与指纹（SHA-256 已全部核验）

| 资产角色 | 绝对路径 | 大小 | SHA-256 |
|---|---|---:|---|
| **最终 Scorer 权重（`V4_three`）** | `/home/syk/workspace/distilled_scorer_v4_independent/independent_safety.ckpt` | 7.81 MB | `f58980da749cc696e88705c076dd4fa8fe5131cc06bddb3256b34fb5ac19bea5` |
| 冻结 Stage-1 Vision+Planner | `/home/syk/b2d_eval_220_local/V4HD_220_20261231/weights/1.pt` | 246.75 MB | `66d769b832daf1a8d767fb525fe8536f08fd58914ad6bbee9edca5cb222ed7b5` |
| Bench2Drive 220 官方 XML | `/home/syk/b2d_eval_220_local/Bench2Drive-0.0.4/leaderboard/data/bench2drive220.xml` | 677 KB | `ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88` |
| V4-HD 原始 HR-v3 训练权重 | `/home/syk/workspace/distilled_scorer_v4_hrv3/best.ckpt` | 7.80 MB | `cdc3d00ad52feb0ba98ffd2084f99d899964cc952dbf88b317849566acf324f9` |
| V4-HD 纯 GT 对照权重（未跑闭环） | `/home/syk/workspace/distilled_scorer_v4_gtonly/best.ckpt` | 7.80 MB | `961ef5c94a83a2dbf1c8fb2eb6c8ad1404d8a7ad9bf89b2a975f28e1050800ea` |
| V6-B 最佳对照权重 | `/home/syk/workspace/distilled_scorer_v6_20270101_2304/B/best.ckpt` | 16.14 MB | `17180ddfe011653442d715aa13e8cf6c3792736b9b5516112d24c6ca56905b77` |
| 最终推理配置文件 | `/home/syk/workspace/distilled_scorer_final_20270102_1035/V4_three.json` | 789 B | 指向 `1.pt` + `independent_safety.ckpt` |

### 0.2 最终成绩速览（官方 Bench2Drive 0.0.4 全量 220 路）

| 模型 | 路线 | DS ↑ | SR ↑ (成功数) | RC ↑ | 碰撞路线 ↓ | Multi-Ability Mean | Overtaking | Merging | Emergency Brake | Smoothness ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V4-HD 独立纯三项（最终锁定）** | **220** | **76.45** | **53.64% (118)** | **96.93%** | **81** | 58.51% | **60.00%** | **46.25%** | **70.00%** | **0.1777** |
| V6-B 去 EP（同三机配对） | 220 | 73.42 | 47.27% (104) | 96.44% | 99 | 56.12% | 51.11% | 41.25% | 56.67% | 0.1717 |
| *V4 融合历史（依赖 Stage-1 EP/NC）* | *220* | *75.85* | *52.27% (115)* | *96.65%* | *88* | *59.75%* | *55.56%* | *41.25%* | *66.67%* | *0.1744* |
| *Stage-1 原生基线（历史）* | *220* | *76.70* | *52.73% (116)* | *95.95%* | *87* | *61.45%* | *57.78%* | *41.25%* | *66.67%* | *0.1769* |

### 0.3 代码库状态与未完成的可选后续项

- **代码库路径**：`/home/syk/workspace/HR`（`HR` 分支已同步推送至 `origin/HR`，全部 **38/38** pytest 单元测试通过）。
- **已完成**：
  - V4-HD（`hrv3` vs `gt_only`）、V5-HD（3 组）、V6-HD（A/B/C/D 4 组）全部训练与同口径开环验证；
  - 独立评分改造（移除 Stage-1 原生 `PhysSafetyScorerHead` 与 HR-v3 教师）及推理期 `distilled_scorer_neutral_ep` 开关；
  - S44（44 路分层全场景）三组同机配对闭环对比（132/132）与官方全量 220 路同机配对闭环对比（440/440）。
- **可选论文补强项（尚未运行，按需触发）**：
  1. **补 `V4-HD gt_only` 纯三项闭环消融**：直接将现成的 `distilled_scorer_v4_gtonly/best.ckpt` 导出为 `fusion_mode="independent_safety"`（零训练）跑 S44 或 220 路闭环，形成“HR-v3 蒸馏增益闭环成立”的直接证据链。
  2. **补 `V4_three` 未来 BEV 冻结/打乱离线消融**：在 4,508 验证帧上验证 `V4_three` 相比冻结第 1 步 `fut_bev` 或打乱 8 步时序的性能下降，证明其安全性确实依赖未来 8 步时空危险场。

---

## 1. 核心科学问题与创新点总结（纯 Scorer 视角）

在冻结已有世界模型教师（HR-v3）与多模态规划器（Stage-1 Planner）的前提下，围绕**复杂交互场景中的闭环选轨安全性**，实验反推出两大科学瓶颈与对应创新点：

1. **科学问题 1（未来风险迁移的选轨过自信与局部危险稀释）→ 创新点 1：非对称世界模型风险蒸馏 + 时空足迹生存分解**
   - **机理**：仅提升未来占据精度并用黑盒解码器池化打分（如 V6-D 未来 IoU 提升 22.8%）仍会在 20 候选取 $\arg\max$ 时发生严重过自信漏判（246 帧可避免碰撞中 193 帧预测 NC $\ge 95\%$）。
   - **方法**：训练期采用**非对称安全底线蒸馏**（真值碰撞 `GT=0` 锁死硬零以阻断教师漏报污染；真值安全 `GT=1` 以 0.5 权重混入 HR-v3 软安全概率迁移 near-miss 边界，叠加 `bev_f16` 场景表征对齐），推理期沿每条候选轨迹的未来 8 步三点车身足迹查询时空危险场并按物理生存律 $P(\text{NC}) = \prod_{t=1}^{8}(1-\sigma(h_t))$ 聚合，赋予“任一未来时刻高危即一票否决”的强归纳偏置。
2. **科学问题 2（进度估计劫持安全约束）→ 创新点 2：纯安全解耦评分范式与对数势垒路由**
   - **机理**：在复杂动态交互与低速博弈场景中，视觉评分器强行耦合预测前进进度（EP）会导致激进长轨迹覆盖碰撞惩罚（V4 加导航 EP 后开环碰撞暴增 73%，201→348；V6-B 仅去 EP 即在 44 路闭环使车碰降 37.5%、DS 升 +3.31）。
   - **方法**：将蒸馏 Scorer 严格收窄为仅输出 `NC/DAC/TTC` 的物理安全校验器，以 $\log\!\left(\text{NC}\cdot\text{DAC}\cdot\frac{7+5\cdot\text{TTC}}{12}\right)$ 构建对数安全势垒，叠加离群值鲁棒（Winsorized）尺度校准的导航一致性重排（`route_align=4.0`），在不造成保守停滞的前提下同步提升完成率与动态交互安全性。

---

## 2. 最终模型（`V4-HD 独立纯三项`）架构、训练与推理规格

### 2.1 训练数据与缓存规范

所有 V4 / V5 / V6 训练与开环验证均严格共用同一份冻结 Stage-1 缓存，训练集与验证集按路线严格互斥（零路线泄露）：

| 缓存目录 | 内容与规格 |
|---|---|
| `/home/syk/workspace/wm_distill/s1/` | 共 **47,433 帧**（训练 **42,925 帧**，验证 **4,508 帧 / 88 条路线 / 92 段录制**）；固定 Stage-1 EMA 生成的 20 条候选轨迹 `candidates.npy` (`[47433, 20, 8, 3]`) 及基线对比用 `phys_probs.npy`（训练时严格不输入学生）。 |
| `/home/syk/workspace/distilled_scorer_cache/` | 全分辨率几何投影输入 `geo_bev_28x18.npy`、粗网格补丁 `patches_6x10.npy` (`[47433, 240, 384]`)、3 帧相对位姿 `rel_poses_3f.npy`、物理真值 `orig_phys.npy` (`[47433, 20, 5]`)。 |
| `/home/syk/workspace/wm_distill/hrv3/` | 特权世界模型教师 HR-v3 离线输出：场景潜表征 `bev.npy` (`[47433, 192, 16, 16]`)、候选软得分 `logits.npy`、未来 24 目标轨迹 `future.npy`、候选风险 `risk.npy`（已校验 47,433 帧候选顺序与 Stage-1 100% 一致）。 |
| `/home/syk/workspace/planner-navsim/bench2drive/data/processed/` | 原始真值 `boxes_sidecar.npz`、`drivable_sidecar.npy`、`sidecar_route_tp.npz`。 |

### 2.2 模型结构与参数量（`GeoSTBEVHDScorer`, `version=4`）

源码位置：[geo_bev.py](file:///home/syk/workspace/HR/agent/dino_drift_hr/distilled_scorer/geo_bev.py) · [model.py](file:///home/syk/workspace/HR/agent/dino_drift_hr/distilled_scorer/model.py)

- **参数量**：训练态 **2,038,674（2.039M）**；部署推理态（剥离全部 `aux_*` 头）**2,011,646（2.012M）**。
- **单帧视觉几何抬升**：接收冻结 DINOv2 四视角（`rgb_front/back/front_left/front_right`, `1148×672`）全分辨率几何 BEV 柱特征（`bev_hw=(28, 18)`, `x∈[-36, 42]m`, `y∈[-24, 24]m`, 高度层 `zs_hd=(0.35, 0.9, 1.5)m`）+ `6×10` 粗补丁交叉注意力细化 + 13 维自车运动与导航状态嵌入 → 单帧 BEV `[B, 128, 28, 18]`。
- **3 帧时空对齐与未来 8 步推演**：按自车相对位姿将历史 2 帧 BEV warp 对齐到当前帧融合为 `st_bev`，经两层 `_BEVBlock` 空间自注意力后，由 `fut_bev_proj` 预测 8 个未来时刻（0.5s–4.0s）的时空特征图 `fut_bev` (`[B, 8, 48, 28, 18]`)。
- **足迹对齐生存评分头**：
  - 沿每条候选轨迹在每个时刻 $t \in \{1..8\}$ 的车身后/中/前三点足迹（偏置 `-1.4, 0.0, +1.4m`）采样 `fut_bev` 与 `st_bev`，输出逐时刻碰撞风险 `z_nc_step`，经生存概率变换 $\log\prod_t (1-\sigma(z_t))$ 与可学习温度/偏置得到 `logit_nc`；
  - 将候选轨迹时间前移 0.5s（`[1:, -1:]`）复用同一风险头得到 `logit_ttc`；
  - 沿车身中心轨迹在 `st_bev` 采样经 `dac_step_head` 平均得到 `logit_dac`；
  - 在 `fusion_mode="independent_safety"` 下，EP 与 Comfort 通道固定置为 `1.0`（不参与候选间排序）。

### 2.3 V4-HD 训练超参、损失函数与检查点导出

源码位置：[train_hd.py](file:///home/syk/workspace/HR/agent/dino_drift_hr/distilled_scorer/train_hd.py)

- **优化配置**：AdamW（`lr=3e-4`, `weight_decay=0.02`, 300 步线性预热 + 余弦退火至 5%），`batch_size=64`，`epochs=20`（单轮约 44 秒），EMA 衰减 `0.996`，随机种子 `42`，梯度裁剪 `1.0`，数据增强含 50% 概率精确左右镜像翻转与 10% 概率历史帧丢弃。
- **总损失函数**（`version=4, distill_mode="hrv3"`）：
  $$\mathcal{L} = \mathcal{L}_{\text{phys}}^{\text{asym}} + 0.5\,\mathcal{L}_{\text{step}} + 0.3\,\mathcal{L}_{\text{bev\_f16}} + 0.3\,\mathcal{L}_{\text{occ}} + 0.15\,\mathcal{L}_{\text{vel}} + 0.15\,\mathcal{L}_{\text{drv}}$$
  - $\mathcal{L}_{\text{phys}}^{\text{asym}}$：对 `NC / TTC` 执行非对称软标签蒸馏（`hr_v3_mix=0.5`，仅当 `GT >= 0.5` 时融合教师 sigmoid 概率，`GT < 0.5` 保持严格 `0.0`），对 `DAC` 仅用纯 GT；
  - $\mathcal{L}_{\text{step}}$：逐 8 步碰撞（`pos_weight=3.0`）与可行驶区域监督；
  - $\mathcal{L}_{\text{bev\_f16}}$：仅对未翻转样本计算学生 `st_bev` 投影与 HR-v3 `bev_f16` 的 $1-\cos$ 损失；
  - $\mathcal{L}_{\text{occ}}, \mathcal{L}_{\text{vel}}, \mathcal{L}_{\text{drv}}$：扩展 `56×36` 栅格上的 9 步占据、$t=0$ 目标速度与可行驶区训练辅助监督（推理期全部剥离）。
- **权重入选与独立化导出**：
  - `distilled_scorer_v4_hrv3` 第 **15 轮 EMA** 入选最佳（当时融合口径唯一达到 `6/6` 开环门槛）；
  - `distilled_scorer_v4_independent/independent_safety.ckpt` 保留完全相同的第 15 轮 EMA 权重张量，仅将 `scorer_config.fusion_mode` 设为 `"independent_safety"`，加载时 `DinoDriftHRModel` 自动设置 `use_phys_scorer=False`、`use_hr_teacher=False`。

### 2.4 闭环推理与控制协议（所有闭环对比严格统一）

- **传感器与仿真**：Bench2Drive 0.0.4 `Track.SENSORS` 四相机（`1600×900` → `1148×672`），CARLA 0.9.15，`quality=Epic`，`no_rendering=false`，`20 Hz` 仿真 / `2 Hz` 重规划，`seed=0`，`amp_dtype=float16`，`use_ema=true`，`smooth_control=false`，20 Hz 纵向/横向 PID 跟踪。
- **在线选轨公式**：
  $$S_{\text{safety}}(m) = \text{NC}_m \cdot \text{DAC}_m \cdot \frac{7 + 5\,\text{TTC}_m}{12}, \qquad S_{\text{final}}(m) = \log\big(\text{clip}(S_{\text{safety}}(m), 10^{-4}, 1)\big) + 4.0 \cdot \sigma_{\text{robust}} \cdot R_{\text{align}}(m)$$
  其中 $\sigma_{\text{robust}}$ 为 Winsorized 离群截断标准差（防止极端低分碰撞候选拉爆方差而冲垮安全势垒），$R_{\text{align}}(m)$ 为候选轨迹与前方 30 m 导航参考线的标准化距离加分。

---

## 3. 完整实验演进历程与验证结果

### 阶段一：V4-HD 训练与 HR-v3 蒸馏有效性的严格对照（开环）

相同架构、相同缓存、相同随机种子下，对比 `v4_hrv3`（第 15 轮）与 `v4_gtonly`（第 11 轮，关闭 `bev_f16` 与 `hr_v3_mix`），产物位于 [paired_report.json](file:///home/syk/workspace/distilled_scorer_v4/paired_report.json)：

| 组别与口径 | 总 AUC | 动态 AUC | 静态 AUC | 场景内 AUC | NC | TTC | 碰撞帧 ↓ | `gt_bce_solo` ↓ | `f16_cos` | 未来 4s `occ_iou` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage-1 原生基线 | 0.7915 | 0.7765 | 0.8811 | 0.7669 | 0.9483 | 0.9366 | 233 | — | — | — |
| V4-HD `gt_only`（融合） | 0.8464 | 0.8403 | 0.8829 | 0.8698 | 0.9479 | 0.9381 | 235 | 0.3147 | -0.0061 | 0.356 |
| **V4-HD `hrv3`（融合）** | **0.8462** | 0.8356 | **0.9098** | **0.8925** | **0.9550** | **0.9474** | **203** | **0.2625** | **0.6567** | **0.376** |
| V4-HD `gt_only`（独立 solo） | 0.8374 | 0.8355 | 0.8482 | 0.8524 | 0.9350 | 0.9193 | — | 0.3147 | -0.0061 | 0.356 |
| **V4-HD `hrv3`（独立 solo）** | **0.8395** | 0.8326 | **0.8810** | **0.8878** | **0.9454** | **0.9326** | — | **0.2625** | **0.6567** | **0.376** |

- **关键发现**：HR-v3 蒸馏在 20/20 个轮次上全面优于纯 GT（NC +0.71 pp `[+0.10, +1.39]`，TTC +0.93 pp `[+0.39, +1.54]`，碰撞净减 32 帧），且同步将 0s–4s 全部时刻的未来占据 IoU 提升 `+0.020 ~ +0.033`、独立安全 BCE 降低 **16.6%**。

---

### 阶段二：V4 独立评分探索、V5-HD 联合进度头与 V6-HD 四组世界模型消融（开环）

随后重点攻关“彻底摆脱 Stage-1 原生 Scorer，实现完全独立打分”，在相同 4,508 验证帧（FP16 口径）上系统测试了 V4 独立版、V5-HD（新增 `ProgressHead` 预测短距事件与条件位移）和 V6-HD（统一 `TrajectoryValueDecoder` 联合预测 4 通道条件概率，四组累计蒸馏：A 纯 GT / B +场景 BEV / C +未来占据 / D +轨迹后果），产物分别见 [V4 独立报告](file:///home/syk/workspace/distilled_scorer_v4_independent/report.md)、[V5 报告](file:///home/syk/workspace/distilled_scorer_v5_20270101_1713/summary.md)、[V6 开环报告](file:///home/syk/workspace/distilled_scorer_v6_20270101_2304/summary.md) 与 [EP 离线消融](file:///home/syk/workspace/distilled_scorer_final_20270102_1035/decision.md)：

| 模型 | 独立无原生头 | 参与排序通道 | 直接选轨碰撞帧 ↓ | `route_align=4` 碰撞帧 ↓ | NC（直接） | TTC（直接） | 未来 8 步平均 IoU |
|---|---|---|---:|---:|---:|---:|---:|
| Stage-1 原生 | 否 | 原生 5 项 | 233 | 318 | 0.9483 | 0.9366 | — |
| V4-HD 融合 (`bl_sdac`) | 否 | 融合 5 项 | 203 | 291 | 0.9550 | 0.9474 | — |
| **V4-HD 独立纯三项** | **是** | **NC, DAC, TTC** | **201** | **275** | **0.9554** | **0.9523** | — |
| V4-HD 独立加导航 EP | 是 | 三项 + 导航 EP + Cmf | 348 | 284 | 0.9228 | 0.9011 | — |
| V5-HD 纯 GT / 主蒸馏 / +EP | 是 | 4 项学习 + Cmf | 320 / 274 / 280 | — / 294 / — | 0.929 / 0.939 / 0.938 | 0.914 / 0.927 / 0.926 | — |
| V5-HD 主蒸馏去 EP | 是 | 三项 + Cmf | 225 | 288 | — | — | — |
| V6-A（纯 GT） | 是 | 4 项条件 + Cmf | 317 | — | 0.9297 | 0.9146 | 0.2839 |
| V6-B（+场景 BEV） | 是 | 4 项条件 + Cmf | 369 | 313 | 0.9182 | 0.9075 | 0.2794 |
| V6-B 去 EP | 是 | 三项 + Cmf | 264 | 310 | — | — | 0.2794 |
| V6-C（+未来占据） | 是 | 4 项条件 + Cmf | 363 | — | 0.9195 | 0.9044 | 0.3352 |
| V6-D（完整蒸馏） | 是 | 4 项条件 + Cmf | 338 | 302 | 0.9250 | 0.9060 | **0.3486** |

- **三项关键诊断发现**：
  1. **未来信息确实被利用**：V6-D 冻结第 1 步未来特征后 `GT_phys` 由 `0.8953` 降至 `0.8809`（碰撞 `338→369`），打乱时序后降至 `0.8882`（碰撞 `354`），两次下降的 95% CI 均不含零。
  2. **黑盒条件解码器存在严重过自信**：V6-D 选中轨迹的平均预测 NC 为 `95.80%`，实际仅 `92.50%`；246 帧可避免碰撞中有 193 帧预测 NC $\ge 95\%$。
  3. **EP 普遍增加碰撞**：无论是 V4 规则 EP（`201→348`）、V5 学习 EP（`225→274`）还是 V6 条件 EP（`264→369` / `264→338`），引入 EP 均显著抬升直接选轨碰撞帧。

---

### 阶段三：V6 四组单机 44 路闭环 & 最终三强同机配对 44 路闭环

1. **V6 四组单 4090 机 44 路闭环（176/176 次仿真）**（[report.md](file:///home/syk/workspace/distilled_scorer_v6_20270101_2304/closed/report.md)）：
   - V6-A：`DS 70.68 / SR 40.91% (18/44) / 碰撞 41`
   - **V6-B**：**`DS 75.33 / SR 52.27% (23/44) / RC 98.57% / 碰撞 32`**（V6 四组最高，但有 1 次行人碰撞）
   - V6-C：`DS 72.46 / SR 47.73% (21/44) / 碰撞 32`
   - V6-D：`DS 72.47 / SR 43.18% (19/44) / 碰撞 31`
   - 结论：增加教师 `future.npy`（C 组）与后果蒸馏（D 组）反而闭环掉分，V6 最佳为仅蒸馏场景 BEV 的 B 组。

2. **三组最终候选同三机配对 44 路闭环（132/132 次仿真）**（[report.md](file:///home/syk/workspace/distilled_scorer_s44_cmp_20270102/report.md)）：
   每条路线锁定在同一台机器（新 4090 机 20 路 / `222` 机 12 路 / 本机 12 路）：

| 模型（同三机严格配对） | DS ↑ | SR ↑ (成功数) | RC ↑ | 违规损失 ↓ | 碰撞路线 ↓ | 总碰撞 ↓ | 车碰 ↓ | 受阻 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V4-HD 独立纯三项（`V4_three`）** | **76.31** | **56.82% (25/44)** | 94.92% | **18.60** | **17** | 27 | 18 | 3 |
| **V6-B 去 EP（`V6B_noep`）** | **76.34** | 52.27% (23/44) | **96.31%** | 19.96 | **17** | **26** | **15** | **2** |
| V6-B 原版（`V6B`） | 73.03 | 52.27% (23/44) | 94.02% | 20.99 | 18 | 35 | 24 | 2 |

- **结论**：`V6B_noep` 相比同机 `V6B` 原版 **DS 提升 +3.31、RC 提升 +2.28 pp、车碰降 37.5%（24→15）**，实证关闭 EP 不仅不会保守卡死，还全面改善闭环表现；淘汰带 EP 的 `V6B`，将 `V4_three` 与 `V6B_noep` 送入全量 220 路终极决选。

---

### 阶段四：官方全量 Bench2Drive 0.0.4 220 路同机配对闭环评测（最终决选）

三机并行严格同配对分片（`remote4090` 4 并发跑全部 116 条非 Town12 路线，`222` 1 并发与 `local` 2 并发各跑 52 条 Town12 路线），共完成 **440/440 次仿真（零崩溃，1,366 个远程文件全部 SHA-256 校验通过）**，产物位于 [distilled_scorer_b2d220_20270102/report.md](file:///home/syk/workspace/distilled_scorer_b2d220_20270102/report.md)：

#### 4.1 官方 220 路总榜对比

| 模型 | DS ↑ | 成功数 | SR ↑ | RC ↑ | 违规损失 ↓ | 碰撞路线 ↓ | 总碰撞 ↓ | 车碰 ↓ | 行人碰 ↓ | 闯红灯 ↓ | 超时停滞 ↓ | Efficiency | Smoothness ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V4-HD 独立纯三项** | **76.45** | **118** | **53.64%** | **96.93%** | 20.48 | **81** | 148 | 91 | 4 | 6 | **8** | 175.82 | **0.1777** |
| V6-B 去 EP | 73.42 | 104 | 47.27% | 96.44% | 23.01 | 99 | 158 | 103 | 4 | 5 | 10 | **178.55** | 0.1717 |
| *V4 融合历史 (220)* | *75.85* | *115* | *52.27%* | *96.65%* | *20.80* | *88* | *144* | *88* | *2* | *7* | *8* | *176.63* | *0.1744* |
| *Stage-1 历史 (220)* | *76.70* | *116* | *52.73%* | *95.95%* | *19.24* | *87* | *138* | *79* | *2* | *3* | *16* | *177.87* | *0.1769* |

*(四组均遇到完全相同的 7 条上游跳过场景：`23700, 23901, 23910, 23918, 23930, 24078, 24098`；剔除后 213 条有效初始化路线上 `V4_three` DS **75.68** / SR **52.11%**，`V6B_noep` DS 72.85 / SR 46.01%。)*

#### 4.2 官方五项驾驶能力（Multi-Ability）与配对统计

| 模型 | Overtaking | Merging | Emergency Brake | Give Way | Traffic Signs | Mean |
|---|---:|---:|---:|---:|---:|---:|
| **V4-HD 独立纯三项** | **60.00%** | **46.25%** | **70.00%** | 30.00% | 86.32% | 58.51% |
| V6-B 去 EP | 51.11% | 41.25% | 56.67% | 40.00% | **91.58%** | 56.12% |
| *V4 融合历史 (220)* | *55.56%* | *41.25%* | *66.67%* | *50.00%* | *85.26%* | *59.75%* |
| *Stage-1 历史 (220)* | *57.78%* | *41.25%* | *66.67%* | *50.00%* | *91.58%* | *61.45%* |

| 220 路同路线配对对照（10,000 次 Bootstrap） | ΔDS [95% CI] | ΔSR (pp) [95% CI] | ΔRC (pp) | DS 胜 / 负 |
|---|---:|---:|---:|---:|
| **V4-HD 独立纯三项 − V6-B 去 EP** | **+3.03** [-0.27, +6.36] | **+6.36** **[+0.91, +12.27]** | +0.49 | 52 / 42 |
| **V4-HD 独立纯三项 − V4 融合历史** | **+0.60** [-2.55, +3.71] | **+1.36** [-3.64, +6.82] | +0.28 | 51 / 43 |
| **V4-HD 独立纯三项 − Stage-1 历史** | -0.25 [-3.02, +2.52] | **+0.91** [-3.64, +5.45] | +0.98 | 40 / 42 |
| V6-B 去 EP − Stage-1 历史 | -3.28 [-6.35, -0.20] | -5.45 [-10.45, -0.45] | +0.49 | 35 / 53 |

- **三机分片全胜**：`remote4090` (116 路) `78.77 vs 76.94`，`222` (52 路) `78.44 vs 70.66`，`local` (52 路) `69.28 vs 68.34`。
- **典型复杂交互场景提升（`V4_three` vs Stage-1）**：`SequentialLaneChange` SR `60% vs 20%`（碰撞路线 `2 vs 4`）、`PedestrianCrossing` SR `80% vs 40%`、`AccidentTwoWays` DS `60.7 vs 37.3`、`ParkingCrossingPedestrian` SR `100% vs 80%`（零碰撞）、`EnterActorFlow` 碰撞路线 `3 vs 5`。

---

## 4. 工程目录地图与代码变更清单

### 4.1 `/home/syk/workspace/HR` 代码改动汇总（38/38 单元测试通过）

| 文件 | 变更内容 |
|---|---|
| `agent/dino_drift_hr/distilled_scorer/` | 新增完整蒸馏 Scorer 模块（`geo_bev.py`, `model.py`, `v6.py`, `train_hd.py`, `eval_independent.py`, `V6_HD.md` 等） |
| `agent/dino_drift_hr/b2d_sensor_agent.py` | 接入 `distilled_scorer` 3 帧 BEV FIFO 推理、独立评分路径、`distilled_scorer_neutral_ep` 开关及 `cliv_gate_stats.json` 审计字段 |
| `agent/dino_drift_hr/model.py` | 支持 `use_phys_scorer=False`（独立 Scorer 时不构建、不加载 Stage-1 原生评分头） |
| `agent/dino_drift_hr/encoder/four_view_dinov2.py` | 支持单次前向输出 `geo_bev_projector` 全分辨率几何特征与粗池化补丁 |
| `agent/dino_drift_hr/physical_metrics.py` | 新增纯轨迹运动学 `trajectory_comfort` 共享函数 |
| `eval_bench2drive.py` & `configs/eval_bench2drive.yaml` | 新增 `distilled_scorer_ckpt` 与 `distilled_scorer_neutral_ep` 配置项并锁入 `manifest.json` |
| `agent/dino_drift_hr/tests/test_distilled_scorer.py`, `test_v6_hd.py` | 38 项端到端/几何/蒸馏隔离/无原生头闭环代理测试 |

### 4.2 实验产物目录索引

| 目录 | 内容说明 |
|---|---|
| `/home/syk/workspace/distilled_scorer_b2d220_20270102/` | **最终官方 220 路评测全量产物**（`V4_three` & `V6B_noep` 完整 220 路 `routes/`、`metrics/`、官方 `merged.json`、`merged_ability.json`、`summary.json`、`report.md`、`per_route.csv`、`paired.csv`） |
| `/home/syk/workspace/distilled_scorer_s44_cmp_20270102/` | S44 三组同机配对闭环对比（`V4_three` / `V6B_noep` / `V6B`，132 次仿真） |
| `/home/syk/workspace/distilled_scorer_final_20270102_1035/` | 最终选型分析、EP 离线消融脚本与推理配置（`V4_three.json`, `V6B.json`, `decision.md`） |
| `/home/syk/workspace/distilled_scorer_v4_independent/` | `V4_three` 独立权重（`independent_safety.ckpt`）与独立开环验证报告 |
| `/home/syk/workspace/distilled_scorer_v4_hrv3/` & `distilled_scorer_v4_gtonly/` & `distilled_scorer_v4/` | V4-HD 训练日志、原始检查点与 `hrv3 vs gt_only` 蒸馏消融报告 |
| `/home/syk/workspace/distilled_scorer_v5_20270101_1713/` | V5-HD 三组训练与开环报告 |
| `/home/syk/workspace/distilled_scorer_v6_20270101_2304/` | V6-HD 四组训练、开环未来消融/校准分析与单 4090 机 44 路闭环产物 |
| `/home/syk/b2d_eval_220_local/V4HD_220_20261231/` | 历史 220 路基线产物（`stage1/full` 与 `v4/full`） |

---

## 5. 机器环境、复现命令与避坑指南

### 5.1 三机环境与推荐并发（严禁在文件中记录密码）

| 机器 | GPU / 显存 | Python 环境 | CARLA & Bench2Drive 路径 | 推荐并发 |
|---|---|---|---|---|
| **本机 (`local`)** | Quadro RTX 6000 (24 GB) | `/home/syk/miniconda3/envs/dreamer/bin/python` | `/home/syk/CARLA_0.9.15`, `/home/syk/b2d_eval_220_local/Bench2Drive-0.0.4` | `servers=2` |
| **内网 `222`** | RTX 5070 Ti (16 GB) | `/home/syk/miniconda3/envs/hr/bin/python` | `/home/syk/CARLA_0.9.15`, `/home/syk/b2d_eval_220_local/Bench2Drive-0.0.4` | `servers=1`（训练首选） |
| **远程 4090 (`remote4090`)** | RTX 4090 (48 GB), 1 TB RAM | `/root/miniconda3/envs/hr/bin/python` | `carla_sh_path=/root/autodl-tmp/HR_CARLA_0.9.15/CarlaUE4.sh`, `carla_python_api=/root/autodl-tmp/CARLA_0.9.15/PythonAPI/carla`, `bench_root=/root/autodl-tmp/Bench2Drive-0.0.4`, `carla_run_user=carla_runner` | `servers=4` |

### 5.2 常用验证命令

```bash
# 1. 运行全部 38 项单元测试
cd /home/syk/workspace/HR && PYTHONPATH=$PWD:$PWD/agent \
  /home/syk/miniconda3/envs/dreamer/bin/python -m pytest agent/dino_drift_hr/tests/ -q

# 2. 复查官方 220 路完整结果与统计报告
/home/syk/miniconda3/envs/dreamer/bin/python \
  /home/syk/workspace/distilled_scorer_b2d220_20270102/collect_report.py

# 3. 严格预检最终模型 V4_three（不启动 CARLA）
bash /home/syk/workspace/distilled_scorer_b2d220_20270102/eval.sh local V4_three check
```

### 5.3 关键避坑清单（面向后续智能体）

1. **远程 4090 磁盘红线**：根分区 `/` 仅剩 ~6.5 GB，所有代码、权重、日志与评测结果**必须写入 `/root/autodl-tmp/`**；且远程非交互 shell 默认无 `python3` PATH，脚本需显式指向 `/root/miniconda3/envs/hr/bin/python`。
2. **远程 4090 CARLA 路径区分**：`CarlaUE4.sh` 使用 `carla_runner` 属主的 `/root/autodl-tmp/HR_CARLA_0.9.15/CarlaUE4.sh`，但 `PythonAPI/carla` 位于 `/root/autodl-tmp/CARLA_0.9.15/PythonAPI/carla`。
3. **跨机配对与协议一致性**：Bench2Drive 单次仿真存在跨机/随机波动（同权重 `V6B` 在不同机器分片间 44 路差可达 2.3 DS），任何对比实验**必须锁定相同路线的机器归属**，并固定 `amp_dtype=float16`、`route_align=4.0`、`use_robust_route_scale=true`、`smooth_control=false`、`seed=0`、`quality=Epic`。
4. **上游 7 条跳过场景**：官方 220 XML 中有 7 条路线存在上游场景初始化跳过（`23700, 23901, 23910, 23918, 23930, 24078, 24098`），各模型表现一致；汇报官方总分时保留全部 220 路与官方聚合脚本对齐，同时单独给出 213 条正常初始化子集分用于核验。
5. **密码与凭据安全**：严禁将任何远程 SSH 密码写入脚本、日志、报告或 Git 仓库，仅在内存 PTY 或临时 `ControlMaster` 套接字中使用并在任务结束后立即销毁套接字。
