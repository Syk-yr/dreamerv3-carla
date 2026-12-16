基于“**以 [World4Scorer](https://arxiv.org/html/2609.36438) 为唯一 Agent、原位嵌入 [DiscoRL（Disco103）](https://github.com/google-deepmind/disco_rl) 进行闭环微调、并解决连续轨迹梯度回传与多模态持续优化**”的核心诉求，我们对上一版设计在 **CARLA Bench2Drive** 闭环场景下的正确性（是否会梯度崩溃/OOM/奖励黑客）**与**必要性（是否存在过度设计）进行逐项批判性审计，并给出面向 Bench2Drive 落地的修正方案与微调路线。

---

### 一、 设计正确性与必要性批判性审计

在直接写代码之前，必须先剔除上一版架构中**在 CARLA 闭环下会失效或引发显存/收敛灾难的假设**：

| 原设计模块 | 审计结论 | 根本原因与 CARLA Bench2Drive 实操隐患 | 修正后精准方案 |
| --- | --- | --- | --- |
| **1. `forward_rollout` 对 29 步序列全量端到端反传** | ❌ **不正确（必然 OOM）** | [World4Scorer](https://arxiv.org/html/2609.36438) 的 4 路图像编码器（DINOv2 ViT-S/14, $672\times 1148$）单帧即产生 15,744 个 tokens（batch=32 推理需 14 GiB）。按 [DiscoTorch](https://github.com/asystemoffields/disco-torch) 默认 `rollout_len=29, batch=64` 联合反传会瞬间突破单机显存极限。 | **视觉骨干冻结与特征缓存**：闭环微调阶段冻结 DINOv2 主干，仅在 Rollout 时前向提取并缓存压缩后的场景 token $s_t$；Path A/B 的梯度反传仅覆盖轻量级的生成器 $G_\theta$、动作编码器 $\phi$、预测器 $P$（仅 ~4.5M 参数）与评分头 $H$。 |
| **2. 直接用 `Disco103` KL 损失联合更新物理评分头 $H$** | ❌ **存在严重冲突（易诱发奖励黑客）** | 原版 [World4Scorer](https://arxiv.org/html/2609.36438) 的 6 个评分头（NC, DAC, DDC, TTC, EP, C）**不含导航路线贴合度**（Appendix E.5 靠推理时外挂 $4\sigma$ 权重的 `route re-ranking` 规则保证沿路线行驶）。若强迫 $H$ 同时拟合几何安全标签与长期路线回报，会破坏安全概率校准。 | **物理安全底线与 RL 博弈头解耦**：保持 6 个物理安全头 $H_{\text{phys}}$ 仅受几何/仿真子项标签 $\mathcal{L}_{\text{out}}$ 监督；新增单层轻量残差头 $\Delta_{\text{RL}}(z_{t,i}+e_t)$，使 `logits` $= \hat{J}_{t,i}^{\text{phys}} + \text{RouteScore} + \Delta_{\text{RL}}$，让 DiscoRL 专注优化长时序博弈而非篡改碰撞概率。 |
| **3. `aux_pi` $[B, N, N]$ 双线性学习 + `z` 强对齐** | ⚠️ **非必要（过度设计）** | $N=64$ 候选轨迹是状态相关的连续提案，$N \times N$（4096 维）帧间动作转移矩阵在动态路况下极度稀疏；且 $P$ 的隐状态 $z_{t,i}$ 已有 $\mathcal{L}_{\text{out}}$ 与 $\mathcal{L}_{\text{fut}}$ 约束，强行用 600 维辅助头重构会干扰特征流形。 | **接口保留、梯度降权**：为满足 [Disco103](https://github.com/asystemoffields/disco-torch) 预训练元网络的 5 元组输入协议，保留 `y, z, q, aux_pi` 投影头，但将 `aux_pi` 初始化为基于运动学连续性的先验软矩阵并施以极小梯度权重（$\le 0.05$），避免拉扯世界模型主干表征。 |
| **4. 多模态两两高斯排斥核 $\mathcal{L}_{\text{rep}}$** | ❌ **反作用（损害同模态最优收敛）** | $N=64$ 候选轨迹中往往有多条轨迹共享同一意图（如安全跟车）。两两排斥核会人为将同簇轨迹推开，把原本收敛到安全中心线的备选轨迹推向碰撞边缘。 | **砍掉 $\mathcal{L}_{\text{rep}}$**：仅保留**锚点 Voronoi 信赖域约束**（将每条轨迹限制在其先验模式中心 $a_i$ 的半径 $r_{\text{mode}}$ 内），结合 DiscoRL 元目标分布 $\hat{\pi}_t$ 本身的多模态软概率质量，即可自然维持多模态覆盖。 |
| **5. Path B 在 Replay Buffer 上离线执行** | ❌ **不稳定（Off-Policy 坐标漂移）** | Path B 更新生成器 $G_\theta$ 后，Buffer 中旧策略采集的轨迹坐标已失效；用过时的元目标 $\hat{\pi}_t$ 指导新生成的连续轨迹会导致方向错误。 | **Path A 离线回放 + Path B 严格在策略（On-Policy）**：Path A 利用 Replay Buffer（配合 Disco103 的 V-trace/Retrace）充分训练世界模型；Path B 仅在**当前最新 Rollout 批次**上执行 1 步轻量连续坐标更新。 |

---

### 二、 面向 CARLA Bench2Drive 的修正融合机制

在 [World4Scorer Appendix E.5](https://arxiv.org/html/2609.36438) 中，其适应 Bench2Drive 后的基线已取得 **73.27 Driving Score**（46.36% 成功率），其核心瓶颈在于**模仿学习生成器缺乏闭环交互反事实修正**与**帧间决策短视**（如雨夜对向车抢行、复杂路口长时阻塞）。在 CARLA 中实现闭环提升，需抓住以下 3 个核心机制：

#### 1. 决策步与物理控制步解耦（对齐 2.0s JEPA 与 29 步 Disco103）

CARLA 默认物理仿真为 20Hz（0.05s），而 World4Scorer 的未来视觉锚定 $\mathcal{L}_{\text{fut}}$ 为 **$t + 2.0\text{s}$**。

* **工程对齐**：设定 **2Hz（$\Delta t = 0.5\text{s}$）为 1 个 RL 决策步**。每个决策步选出最优轨迹 $\tau_t^\star$ 后，底层 LQR/PID 控制器在 CARLA 中连续执行 10 个物理步（0.5s），并将这 10 步的密集环境奖励按 $\gamma_{\text{sub}}=0.99$ 折叠为单步奖励 $r_t$。
* **时域协同**：由此，**第 $t+4$ 个决策步恰好对应 $+2.0\text{s}$ 的未来观测 $o_{t+2\text{s}}$**，可直接为 $\mathcal{L}_{\text{fut}}$ 提供真实闭环视觉锚定；而 Disco103 的 `rollout_len=29` 恰好覆盖 **$14.5\text{s}$** 的完整路口博弈或变道超车周期。

#### 2. “安全门控 + 路线引导 + RL 残差”三元效用对齐

为了在不破坏 World4Scorer 已有高分安全评估的前提下引入 DiscoRL 的长远策略优化，将送入 Disco103 的动作 `logits` 定义为：


$$\text{logits}_{t,i} = \underbrace{\hat{J}_{t,i}^{\text{phys}}}_{\text{World4Scorer 6项物理安全分}} + \underbrace{w_{\text{route}} \cdot S_{\text{route}}(\tau_{t,i}, \text{route}_t)}_{\text{20m/30m 航线贴合先验}} + \underbrace{\Delta_{\text{RL}}(z_{t,i} + e_t)}_{\text{DiscoRL 闭环博弈残差头}}$$

* **直观效果**：遇到静止障碍物需要借道绕行或无保护左转需要短暂降速让行时，局部物理分 $\hat{J}^{\text{phys}}$ 可能会给静止等待和冒进打平分；此时 $\Delta_{\text{RL}}$ 在 Disco103 跨生命周期 Meta-RNN 的长期回报驱动下，学会为“主动减速让行”或“大曲率绕行”赋予正残差，并通过 Path B 将梯度传回生成器 $G_\theta$，把对应的候选轨迹微调得更平滑、更早启动绕行。

#### 3. 轻量级双通路微调（保持多模态与防坍缩）

* **Path A（世界模型校准，保留 $\operatorname{sg}[\tau_{t,i}]$）**：每收集 1 轮闭环 Rollout，利用 CARLA 内置的障碍物包围盒（agent boxes）与可行驶区域光栅（drivable-area raster）**在线为全部 $N=64$ 条候选轨迹生成真实的反事实 6 维子项标签**（无需等到碰撞发生才学到负样本！）。混合来自 Bench2Drive 1000-clip 词表的 16 条负样本，用 $\mathcal{L}_{\text{Disco}} + \mathcal{L}_{\text{out}} + 0.1 \mathcal{L}_{\text{fut}}$ 更新 $\phi, P, H, \Delta_{\text{RL}}$。
* **Path B（生成器微调，关闭 $\operatorname{sg}[\tau_{t,i}]$，冻结 $\phi, P, H$）**：仅在最新采集的 On-Policy 批次上，利用 Disco103 输出的软策略目标 $\operatorname{sg}[\hat{\pi}_{t,i}]$ 加权计算连续坐标梯度，并叠加**锚点信赖域损失**与**可微 LQR 跨帧连续性损失**（替换掉不可微的二值 EC 检查），同时对生成器学习率施加严格裁剪（如 $1 \times 10^{-5}$），确保微调只做“动力学精修”而不破坏预训练多模态结构。

---

### 三、 CARLA Bench2Drive 闭环微调与提升实施路线

1. **搭建 Bench2Drive 2Hz 闭环 Gym 包装器与在线反事实标注器:** 第 1 步：对齐时间尺度并提取多模态密集监督信号.
将 CARLA Bench2Drive 封装为标准多进程向量化环境（建议 3~4 个并行 CARLA 实例，避免单进程渲染阻塞）。每个环境步长固定推进 0.5s（10 个 0.05s 物理控制步），返回当前 4 路相机特征（通过冻结的 DINOv2 ViT-S/14 实时编码为 $s_t$）、自车状态 $e_t$、20m 航线点以及折叠后的密集奖励 $r_t$（融合路线进度、碰撞惩罚、闯红灯/偏离惩罚及平滑度惩罚）。同时在仿真器端挂载轻量几何查询器，对当前帧生成的 64 条候选轨迹在线计算精确的 `NC, DAC, DDC, TTC, EP, C` 标签。


2. **加载预训练权重并注入 Disco103 原位接口头:** 第 2 步：零新增独立 Agent，最小化冷启动破坏.
加载 World4Scorer 在 Bench2Drive 1000-clip 上预训练好的权重作为初始化基座。在模型内部挂载零初始化（或极小方差初始化）的残差价值头 $\Delta_{\text{RL}}$ 与 Disco 协议投影头 `y_proj, z_proj, q_proj`，确保微调第 0 步的策略分布与原版 World4Scorer（73.27 Driving Score）完全一致，避免微调初期车辆在路口随机乱撞。


3. **阶段一热启动：冻结生成器，仅运行 Path A 对齐元网络状态:** 第 3 步：前 200~300 个更新步，稳定 Disco103 Meta-RNN.
在闭环环境中开启探索采样（利用 `logits` 的温度采样 $\tau_{\text{temp}} = 0.5$），收集长度 $T=29$ 步的轨迹段。此阶段完全冻结图像骨干与轨迹生成器 $G_\theta$，仅运行 Path A 更新 $\Delta_{\text{RL}}$、Disco 投影头以及微调预测器 $P$（学习率 $5 \times 10^{-5}$，$\mathcal{L}_{\text{fut}}$ 梯度按 0.05 缩放）。使 `DiscoMetaNet` 的慢变隐状态 $(h_t, c_t)$ 适应 CARLA 驾驶奖励尺度。


4. **阶段二协同微调：交替开启 Path A 与 On-Policy Path B:** 第 4 步：打通连续轨迹微调与多模态同步演进.
解冻生成器 $G_\theta$（使用极小学习率 $1 \times 10^{-5}$ 与 `ClippedAdam`）。在每个更新周期中，先从混合缓冲区采样执行 2~4 次 Path A 更新以校准最新交互场景下的世界模型评分流形；随后在当前最新 On-Policy 批次上执行 1 次 Path B 更新，利用 $\operatorname{sg}[\hat{\pi}_{t,i}]$ 沿冻结的 $\phi \to P \to H$ 链路回传连续轨迹坐标梯度，并施加锚点信赖域与软惯性平滑约束。


5. **课程学习调度与 220 条 Bench2Drive 全量闭环验证:** 第 5 步：针对长尾交互场景定向拔高.
训练时优先采样 World4Scorer 原版失败率较高的交互密集型场景（如无保护左转、施工占道绕行、雨夜路口会车）。每训练 500 步在 Bench2Drive 220 条官方评估路线上以确定性模式（关闭探索噪声，保留 `Route re-ranking` 与 `Command retention`）评测 Driving Score、Success Rate 与 Comfort 指标，观察相对 73.27 基线的净增益。