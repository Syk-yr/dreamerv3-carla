# V5-HD 四项联合评分

V5-HD 使用冻结的四路视觉特征和 Planner 候选轨迹，从随机初始化开始联合训练学生时空 BEV、未来八步特征、共享的 NC/TTC 风险头、DAC 头和 EP 头。舒适度直接按轨迹运动学计算。原生评分头和 HR-v3 教师都不参与独立推理。

## 训练入口

在 HR 根目录使用模块 `agent.dino_drift_hr.distilled_scorer.train_hd`。命令行默认 `--version 5`。复现 V4 时指定 `--version 4`。代码中直接创建配置时显式使用 `GeoSTBEVConfig(version=5)`，旧的无版本配置按 V4 解析。

| 实验 | 选项 | 监督 |
|---|---|---|
| 纯 GT | `--version 5 --distill-mode gt_only` | 关闭教师分数和特征蒸馏 |
| 主方案 | `--version 5 --distill-mode hrv3` | NC/TTC 非对称蒸馏、BEV 特征蒸馏、纯 GT 的 DAC 和 EP |
| EP 蒸馏消融 | 主方案加 `--ep-teacher-mix 0.5` | 仅对专家位移大于 5 米的候选 EP 混入教师信号。0.5 为示例值 |

每组使用独立的 `--out-dir`。默认 20 轮、批量 64、种子 42、学习率 3e-4。训练入口不从 V4 检查点续训。现有目录可按以下方式复用。

| 选项 | 相对工作区的目录 | 主要用途 |
|---|---|---|
| `--patch-cache-dir` | `distilled_scorer_cache` | 投影后的视觉特征、历史姿态、五项物理标签 |
| `--s1-cache-dir` | `wm_distill/s1` | 候选、样本索引、数据划分和历史索引。验证时读取原生分数作为对照 |
| `--oracle-dir` | `wm_distill_v2/oracle` | 自车状态、交通参与者状态和可选教师输出。纯 GT 仍使用 ego、cur 和 mask |
| `--processed-root` | `planner-navsim/bench2drive/data/processed` | 专家轨迹、交通参与者框、可行驶区域监督 |

## EP 定义

同一帧只预测一组场景级变量。令 `q` 为未来 4 秒专家终点位移不超过 5 米的概率，`D` 为超过 5 米时的条件位移，`s_i` 为候选终点沿当前导航目标方向的投影。

```text
EP_i = q + (1 - q) * clamp(s_i / D, 0, 1)
score_i = NC_i * DAC_i * (5 * EP_i + 5 * TTC_i + 2 * Comfort_i) / 12
```

缺少有效导航方向时 EP 取 1。短距离标签只取消额外的前进奖励，不强制车辆停车。参考位移由模型估算，与其他候选的长度无关。

训练用 `sample_idx.npy` 映射到 `sidecar_route_tp.npz` 的 `fut`，取末步二维位移的模长，仅用于监督。左右镜像保持位移模长不变。每条候选的 EP 标签取 `orig_phys.npy[...,3]`。三项损失等权相加后乘 `--ep-weight`，默认 0.3。候选 EP 用 Smooth L1，短距离事件用 BCE，长距离回归用 20 米归一化后的 Smooth L1。全短距离批次的距离损失为零。

## 验证与推理

- `best.ckpt` 依次按六项门槛是否全部通过、通过数、选轨 GT_phys、较低的联合验证损失选优。`best_loss.ckpt` 单按纯 GT 安全 BCE 加权合并 EP 损失选优。日志含 `ep_mae`、`short_accuracy` 和 `long_distance_mae_m`。
- 独立评测入口为 `agent.dino_drift_hr.distilled_scorer.eval_independent`。指定 `--checkpoint` 为 V5 权重，复用上述三个非 oracle 数据目录和单独的输出目录。使用 `--v4-checkpoint` 可加入原始 V4 的 `bl_sdac`、`solo` 及独立对照。默认还比较同一 V5 仅将 EP 固定为 1 的结果。
- 默认按原始综合分选轨。另传 `--route-replay` 指向带 `sample_idx` 与 `bonus[N,M]` 的 NPZ 时，同时报告 `route_align=4` 的离线重排结果。必须使用同一 Planner、验证样本及候选顺序。离线重排不产生闭环 DS 或 SR。
- SensorAgent 通过 `distilled_scorer_ckpt` 加载 V5。V5 只接受独立模式，拒绝原生评分 logits。可直接使用仅含 vision 和 planner 的权重。车端输出 `phys_probs[B,M,5]` 的通道顺序为 NC、DAC、TTC、EP、Comfort。
