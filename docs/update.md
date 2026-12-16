我已完整理解你的核心需求。为了确保我们的架构设计完全对齐，首先对你的需求及核心技术挑战复述如下：

### 一、 需求复述与核心挑战拆解

1. **核心架构目标（单智能体原位嵌入）**：
你希望将 [World4Scorer](https://arxiv.org/html/2609.36438)（基于生成-评分范式与结果锚定潜在世界模型的自动驾驶规划器）直接作为唯一的策略智能体（Agent），原位嵌入到 Google DeepMind 的 [DiscoRL](https://github.com/google-deepmind/disco_rl)（[Nature 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12695655/)）元学习框架中进行闭环强化学习（RL）微调，**不额外构建独立的 RL Actor 或 Critic 网络**。
2. **核心矛盾 1：不构建新 Agent 前提下的连续轨迹梯度回传**：
* 在原版 [World4Scorer](https://arxiv.org/html/2609.36438) 的公式 (1) 中，动作编码器对候选轨迹坐标施加了梯度截断操作 $q_{t,i} = \phi(\operatorname{sg}[\tau_{t,i}])$，导致评分损失仅能更新动作编码器 $\phi$、共享预测器 $P$ 和评分头 $H$，无法回传至多模态轨迹生成器 $G_\theta$。
* 同时，[DiscoRL（Disco103）](https://github.com/asystemoffields/disco-torch) 的元网络 $U_\eta$ 接收离散动作维度的策略与预测张量并输出 KL 散度目标。我们需要在不引入外部独立策略网络的前提下，打通**从 DiscoRL 元目标经由世界模型评分流形回传至连续轨迹坐标 $\tau_{t,i}$ 的可微梯度链路**。


3. **核心矛盾 2：最优轨迹精调与多模态轨迹簇的持续协同优化**：
* 若直接放开 $\operatorname{sg}[\tau_{t,i}]$ 并最大化评分，生成器极易陷入**世界模型奖励黑客（Scorer Exploitation，即向预测器盲区生成对抗性越界轨迹）**以及**模态坍缩（Mode Collapse，所有候选轨迹坍缩至单一高分轨迹，丧失多模态博弈能力）**。
* 我们需要利用 [DiscoRL](https://github.com/google-deepmind/disco_rl) 的多动作分布目标与长期辅助预测机制，在闭环微调中同时实现**最优/精英轨迹的动力学精调**与**多模态候选轨迹簇的多样性演进**。


4. **核心矛盾 3：World4Scorer 与 DiscoRL 的深度优势互补**：
* 充分利用 [World4Scorer](https://arxiv.org/html/2609.36438) 的**结果锚定潜在状态（Outcome-Grounded Latent State $z_{t,i}$）、未来视觉特征锚定（Observed-Future JEPA Anchor）与惯性重排序（Inertial Re-Ranking）**提供的高保真局部曲率约束（GGN 信赖域），结合 [DiscoRL](https://github.com/google-deepmind/disco_rl) 的**双时间尺度元学习规则（逆向轨迹 RNN + 跨生命周期 Meta-RNN）与自举预测能力**，克服纯监督或单步仿真评分的短视性。



---

### 二、 整体框架设计：World4Scorer-DiscoRL 原位深度融合架构

为了在不新建外部 Agent 的前提下融合两者，我们将 [World4Scorer](https://arxiv.org/html/2609.36438) 的 **$N$ 条动态候选轨迹池 $\mathcal{C}_t = \{\tau_{t,i}\}_{i=1}^N$** 视为状态相关的**动态动作词表（Dynamic Action Vocabulary，维度 $A = N$）**，并将共享预测器 $P$ 输出的候选潜在状态 $z_{t,i} \in \mathbb{R}^{256}$ 直接复用为 [DiscoRL](https://github.com/asystemoffields/disco-torch) 的动作条件隐状态表征。

```svg
<svg viewBox="0 0 680 304" xmlns="http://www.w3.org/2000/svg">
  <style>
    :root {
      --lumi-ink: light-dark(#000000, #e0e0e0);
      --lumi-muted: light-dark(#5f6368, #9aa0a6);
      --lumi-dim: light-dark(#f2f0f0, #242528);
      --lumi-container: light-dark(#e8e6e6, #2d2f33);
      --lumi-outline: light-dark(#727676, #9a9b9c);
      --lumi-accent-bg: light-dark(#dcf1ff, #192967);
      --lumi-primary: light-dark(#3186ff, #9dd2ff);
      --lumi-sans: 'Google Sans Flex', var(--font-family, 'Google Sans', sans-serif);
      --lumi-mono: 'Google Sans Code', ui-monospace, monospace;
    }
    text { font-weight: 400; stroke: none; }
    .t-l1 { font-family: var(--lumi-sans); font-size: 15px; fill: var(--lumi-ink); }
    .t-l2 { font-family: var(--lumi-mono); font-size: 13px; font-style: italic; fill: var(--lumi-ink); }
    .t-l4 { font-family: var(--lumi-sans); font-size: 13px; fill: var(--lumi-muted); }
    .node-step { fill: var(--lumi-dim); stroke: none; }
    .node-focal { fill: var(--lumi-accent-bg); stroke: var(--lumi-primary); stroke-width: 1.25; }
    .node-store { fill: var(--lumi-container); stroke: var(--lumi-outline); stroke-width: 1; }
    .edge-seg { fill: none; stroke: var(--lumi-ink); stroke-width: 1.3; stroke-linecap: round; stroke-dasharray: 0 4; }
    .edge-arrow { fill: none; stroke: var(--lumi-ink); stroke-width: 1.3; stroke-linecap: round; stroke-dasharray: 0 4; marker-end: url(#lumi-caret); }
  </style>
  <defs>
    <marker id="lumi-caret" viewBox="0 0 10 10" refX="7.5" refY="5" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto">
      <path d="M 3 1.2 L 7.5 5 L 3 8.8" fill="none" stroke="var(--lumi-ink)" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round" />
    </marker>
  </defs>

  <rect class="node-step" x="20" y="24" width="180" height="80" rx="40" />
  <text class="t-l1" x="110" y="55" text-anchor="middle" dominant-baseline="central">Scene & Gen G_θ</text>
  <text class="t-l2" x="110" y="77" text-anchor="middle" dominant-baseline="central">s_t, N trajectories</text>

  <line class="edge-arrow" x1="208" y1="64" x2="242" y2="64" />

  <rect class="node-focal" x="250" y="24" width="180" height="80" rx="40" />
  <text class="t-l1" x="340" y="55" text-anchor="middle" dominant-baseline="central">JEPA Predictor P</text>
  <text class="t-l2" x="340" y="77" text-anchor="middle" dominant-baseline="central">Latent states z_{t,i}</text>

  <line class="edge-arrow" x1="438" y1="64" x2="472" y2="64" />

  <rect class="node-step" x="480" y="24" width="180" height="80" rx="40" />
  <text class="t-l1" x="570" y="55" text-anchor="middle" dominant-baseline="central">Scorer & Heads</text>
  <text class="t-l2" x="570" y="77" text-anchor="middle" dominant-baseline="central">logits, y, z, q, aux</text>

  <line class="edge-seg" x1="570" y1="112" x2="570" y2="132" />
  <rect x="522" y="140" width="96" height="20" rx="10" fill="var(--lumi-dim)" />
  <text class="t-l2" x="570" y="150" text-anchor="middle" dominant-baseline="central">Rollout τ</text>
  <line class="edge-arrow" x1="570" y1="168" x2="570" y2="188" />

  <rect class="node-focal" x="480" y="196" width="180" height="80" rx="40" />
  <text class="t-l1" x="570" y="227" text-anchor="middle" dominant-baseline="central">DiscoRL MetaNet</text>
  <text class="t-l2" x="570" y="249" text-anchor="middle" dominant-baseline="central">Targets π̂, q̂, ẑ, ŷ</text>

  <line class="edge-arrow" x1="472" y1="236" x2="438" y2="236" />

  <rect class="node-store" x="250" y="196" width="180" height="80" rx="40" />
  <text class="t-l1" x="340" y="227" text-anchor="middle" dominant-baseline="central">Path A: Scorer</text>
  <text class="t-l4" x="340" y="249" text-anchor="middle" dominant-baseline="central">KL + Outcome + JEPA</text>

  <line class="edge-arrow" x1="340" y1="188" x2="340" y2="112" />
  <line class="edge-arrow" x1="242" y1="236" x2="208" y2="236" />

  <rect class="node-store" x="20" y="196" width="180" height="80" rx="40" />
  <text class="t-l1" x="110" y="227" text-anchor="middle" dominant-baseline="central">Path B: Gen Grad</text>
  <text class="t-l4" x="110" y="249" text-anchor="middle" dominant-baseline="central">Frozen P/H + Drift</text>

  <line class="edge-arrow" x1="110" y1="188" x2="110" y2="112" />
</svg>
```

#### 1. 无新 Agent 的张量同构映射（In-Place Isomorphic Mapping）

[DiscoRL（Disco103）](https://github.com/asystemoffields/disco-torch) 要求内层智能体的前向传播输出标准五元组字典 `(logits, y, z, q, aux_pi)`。我们无需外挂独立策略网络，直接在 [World4Scorer](https://arxiv.org/html/2609.36438) 的共享预测器 $P$ 和评分头 $H$ 上建立轻量级同构映射头：

| DiscoRL 接口张量 | 维度要求（$A=N$） | World4Scorer 原位特征源与映射机制 | 深度融合优势 |
| --- | --- | --- | --- |
| **`logits`** | $[B, N]$ | 直接采用 [World4Scorer](https://arxiv.org/html/2609.36438) 融合惯性重排序后的综合效用分：$\tilde{J}_{t,i} = (\hat{J}_{t,i} + \lambda_{\text{state}} \Psi_{t,i}) / T_{\text{temp}}$ | 将安全门控项 $\mathcal{G}=\{\text{NC, DAC, DDC}\}$、舒适/进度项 $\mathcal{A}=\{\text{TTC, EP, C}\}$ 与跨帧 LQR 兼容惩罚 $\Psi_{t,i}$ 直接转化为 RL 先验策略分布 $\pi_\theta(i \mid o_t)$ |
| **`y`** | $[B, 600]$ | 由场景全局池化特征 $\operatorname{Pool}(s_t)$ 与自车状态 $e_t$ 经单层线性投影 $W_y(\operatorname{LN}(\bar{s}_t + e_t))$ 生成 | 承接 [DiscoRL](https://pmc.ncbi.nlm.nih.gov/articles/PMC12695655/) 跨时间步的自举状态价值与未来策略熵预测 |
| **`z`** | $[B, N, 600]$ | 直接由 [World4Scorer](https://arxiv.org/html/2609.36438) 每个候选轨迹的预测器隐状态 $z_{t,i} \in \mathbb{R}^{256}$ 经投影头 $W_z(z_{t,i} + e_t)$ 映射得到 | 让 DiscoRL 的动作条件辅助预测 $\hat{z}$ 与 World4Scorer 的结果锚定状态 $z_{t,i}$ 共享同一潜在流形，消除未执行轨迹的预测盲区 |
| **`q`** | $[B, N, 601]$ | 由候选隐状态 $z_{t,i} + e_t$ 与评分头子项 logit $\boldsymbol{\ell}_{t,i} \in \mathbb{R}^6$ 拼接后，经线性层输出 601 维分类分布（2-hot 编码） | 将 World4Scorer 的单步 4s 仿真结果分 $\hat{J}_{t,i}$ 扩展为多步闭环折扣回报的 Retrace 分布估计 |
| **`aux_pi`** | $[B, N, N]$ | 利用候选集自注意力特征 $Z_t \in \mathbb{R}^{N \times 256}$ 计算双线性注意力矩阵 $\operatorname{Softmax}(Z_t W_{\text{trans}} Z_t^\top)$ | 建模执行第 $i$ 条轨迹后下一帧向 $N$ 个多模态锚点转移的帧间先验，与惯性重排序天然契合 |

---

#### 2. 突破 $\operatorname{sg}[\tau_{t,i}]$ 限制：双通路可微梯度路由（Dual-Pathway Gradient Routing）

若直接删去 [World4Scorer](https://arxiv.org/html/2609.36438) 公式 (1) 中的 $\operatorname{sg}[\tau_{t,i}]$，在一个反向传播步中同时更新生成器 $G_\theta$ 和预测器 $P$，会导致两个问题：① 评分损失 $\mathcal{L}_{\text{out}}$ 会强迫生成器去迁就错误的评分头预测；② 生成器会沿着预测器 $P$ 的高维盲区制造虚假高分轨迹。因此，我们设计**双通路交替/解耦梯度回传机制**：

* **通路 A：世界模型与评分器强化更新通路（保持 $\operatorname{sg}[\tau_{t,i}]$，更新 $\phi, P, H, g$ 及 Disco 投影头）**
* 在该通路上，候选轨迹坐标对生成器保持截断 $q_{t,i}^{\text{det}} = \phi(\operatorname{sg}[\tau_{t,i}])$。
* 联合损失由 [DiscoRL](https://github.com/asystemoffields/disco-torch) 的元网络目标损失与 [World4Scorer](https://arxiv.org/html/2609.36438) 的结果/未来锚定损失共同构成：

$$\mathcal{L}_{\text{Scorer}} = \underbrace{D_{\text{KL}}(\hat{\pi}_t \,\Vert{}\, \pi_\theta) + D_{\text{KL}}(\hat{y}_t \,\Vert{}\, y_\theta) + D_{\text{KL}}(\hat{z}_{t,i^\star} \,\Vert{}\, z_{\theta,i^\star}) + D_{\text{KL}}(\hat{q}_{t,i^\star} \,\Vert{}\, q_{\theta,i^\star})}_{\text{DiscoRL 元学习更新规则目标 }\mathcal{L}_{\text{Disco}}} + \lambda_{\text{out}} \mathcal{L}_{\text{out}} + \lambda_{\text{fut}} \mathcal{L}_{\text{fut}}$$


* **核心物理意义**：[World4Scorer](https://arxiv.org/html/2609.36438) 的 Proposition 1 证明了未来视觉监督 $\mathcal{L}_{\text{fut}}$（+2.0s DINOv2/BEV 特征余弦对齐）与多候选结果监督 $\mathcal{L}_{\text{out}}$ 能将参数局部的广义高斯-牛顿（GGN）曲率矩阵增强为 $G = G_{\text{out}} + \lambda_{\text{fut}} G_{\text{fut}}$，从而严格压缩未执行候选轨迹之间的分数敏感度半径 $\rho_{ij}(G)$。这为通路 B 提供了**平滑、抗欺骗且具备真实物理因果的梯度场**。


* **通路 B：多模态轨迹生成器路径导数回传通路（开启坐标梯度 $\nabla_{\tau_{t,i}}$，冻结 $\phi, P, H$ 参数）**
* 在更新轨迹生成器 $G_\theta$ 时，我们将 $\phi, P, H$ 视为**已校准的可微物理价值场（Differentiable Outcome-Grounded Critic Field）**，临时关闭其参数梯度（`requires_grad_(False)`），但开启对输入轨迹坐标 $\tau_{t,i} = G_\theta(s_t, e_t, a_i)$ 的计算图：

$$q_{t,i}^{\text{grad}} = \phi(\tau_{t,i}), \quad z_{t,i}^{\text{grad}} = P_{\text{frozen}}(Q_t^{\text{grad}}, \operatorname{sg}[s_t]), \quad \hat{J}_{t,i}^{\text{grad}} = H_{\text{frozen}}(z_{t,i}^{\text{grad}} + e_t)$$


* 此时，[DiscoRL](https://github.com/google-deepmind/disco_rl) 元网络给出的目标策略分布 $\hat{\pi}_t \in \Delta^{N-1}$ 与分类动作价值期望 $\bar{Q}_{t,i} = \sum_k v_k \hat{q}_{t,i,k}$ 将作为**模态加权系数**，沿着雅可比矩阵 $\frac{\partial \hat{J}_{t,i}^{\text{grad}}}{\partial z_{t,i}} \frac{\partial z_{t,i}^{\text{grad}}}{\partial q_{t,i}} \frac{\partial \phi(\tau_{t,i})}{\partial \tau_{t,i}} \frac{\partial \tau_{t,i}}{\partial \theta_G}$ 直接回传至生成器 $G_\theta$！



---

#### 3. 多模态轨迹持续演化与最优轨迹精调的协同机制

为了在通路 B 的连续坐标更新中**既精调最优轨迹，又防止 $N$ 条多模态轨迹坍缩为同一条轨迹**，我们将生成器总损失 $\mathcal{L}_{\text{Gen}}$ 设计为四项协同机制：

1. **DiscoRL 元分布加权的多模态梯度牵引（Meta-Distribution Weighted Coordinate Ascent）**：
* 不同于传统 RL 只对执行的单条动作 $i_t^\star$ 回传策略梯度，[DiscoRL](https://github.com/asystemoffields/disco-torch) 的 `pi_conv` 头针对所有 $N$ 个候选动作输出了完整的目标分布 $\hat{\pi}_t = [\hat{\pi}_{t,1}, \dots, \hat{\pi}_{t,N}]$。
* 我们对所有 $N$ 条候选轨迹按其元目标概率 $\hat{\pi}_{t,i}$（或 Top-$K$ 精英模态掩码 $\mathcal{E}_t$）加权最大化其世界模型效用分与元价值预测：

$$\mathcal{L}_{\text{RL-coord}} = -\sum_{i=1}^N \operatorname{sg}[\hat{\pi}_{t,i}] \cdot \left( \hat{J}_{t,i}^{\text{grad}} + \eta_q \mathbb{E}[q_{\text{frozen}}(z_{t,i}^{\text{grad}})] \right)$$


* **效果**：高优模态（如最优超车或左转轨迹）获得最大的 $\hat{\pi}_{t,i}$ 权重，从而在连续坐标空间进行高强度安全与舒适度精调；次优但合理的备选模态同样获得按比例分配的局部梯度修正，实现全模态同步演进。


2. **锚点拓扑绑定与多模态漂移排斥场（Anchor-Tethered Drift & Diversity Preservation）**：
* 为彻底杜绝次优模态向最优模态坍缩，利用多模态生成器的先验锚点簇 $\{a_i\}_{i=1}^N$（或分簇中心）施加**模态归属信赖域（Voronoi Mode Trust-Region）**与**核排斥漂移项（Repulsive Drift Field）**：

$$\mathcal{L}_{\text{div}} = \lambda_{\text{anchor}} \sum_{i=1}^N \max\left(0, \Vert{}\tau_{t,i} - a_i\Vert{}_2 - r_{\text{mode}}\right)^2 + \lambda_{\text{rep}} \sum_{i=1}^N \sum_{j \in \mathcal{N}(i)} \exp\left(-\frac{\Vert{}\tau_{t,i} - \operatorname{sg}[\tau_{t,j}]\Vert{}_2^2}{2\sigma_d^2}\right)$$


* **效果**：每条候选轨迹只能在自身负责的拓扑意图邻域（半径 $r_{\text{mode}}$）内沿着 $\nabla_{\tau} \hat{J}_{t,i}^{\text{grad}}$ 寻找局部最优解，而局部高斯排斥核确保同一意图簇内的速度/横向微调曲线保持空间张力。


3. **惯性重排序的可微动力学正则（Differentiable LQR Inertial Continuity Loss）**：
* 原版 [World4Scorer](https://arxiv.org/html/2609.36438) 的惯性重排序 $\Psi_{t,i} = \log(0.01 + 0.99 c_{\text{EC}}(\pi_{t-1}, \tau_{t,i}))$ 是一个不可微的二值阶跃函数（解决了 71.3% 的帧间分数-连续性冲突，将 NAVSIM-v2 的扩展舒适度 EC 从 77.0 提升至 92.8）。
* 在 RL 微调中，我们将上一帧选定轨迹 $\pi_{t-1}$ 与当前最优/精英候选轨迹 $\tau_{t,i}$ 在公共时间窗（如重叠的 3.5s 窗口）上的位置、加速度与加加速度（Jerk）差分构建为**可微软惯性损失**：

$$\mathcal{L}_{\text{inertial}} = \sum_{i \in \mathcal{E}_t} \operatorname{sg}[\hat{\pi}_{t,i}] \cdot \left( w_a \Vert{}\ddot{\tau}_{t,i}^{[0:H_c]} - \ddot{\pi}_{t-1}^{[\Delta t:H_c+\Delta t]}\Vert{}_2^2 + w_j \Vert{}\dddot{\tau}_{t,i}^{[0:H_c]} - \dddot{\pi}_{t-1}^{[\Delta t:H_c+\Delta t]}\Vert{}_2^2 \right)$$


* 这使得生成器在源头上直接生成满足跨帧动力学连续性的轨迹，避免闭环高频重规划时的方向盘抖动。


4. **反事实负样本库（Counterfactual Bank）与胜者全得锚定（$\mathcal{L}_{\text{WTA}}$）防越界约束**：
* 保留小权重的专家/历史高回报轨迹 $\mathcal{L}_{\text{WTA}}$（仅作用在距离参考轨迹最近的单个候选上），并在通路 A 中持续混入 [World4Scorer](https://arxiv.org/html/2609.36438) 的 16 条扰动负样本库轨迹（$\mathcal{L}_{\text{bank}}$），防止生成器在连续梯度上升时将轨迹推入预测器未见过的 OOD 区域。



---

### 三、 实施步骤与工程落地路线

以下为将该融合框架在 PyTorch 与闭环仿真器（如 CARLA / Bench2Drive 或 NAVSIM 闭环环境）中落地的 6 个标准阶段：

1. **封装 World4ScorerDiscoAgent 统一智能体接口:** 阶段 1：原位对接 Disco103 张量协议，零新增独立 Agent.
在现有 `World4Scorer` 模型类中新增三个轻量级投影层：`y_proj: Linear(256, 600)`、`z_proj: Linear(256, 600)` 与 `q_proj: Linear(256 + 6, 601)`。前向传播时，提取预测器 $P(Q_t, s_t)$ 输出的候选状态矩阵 $Z_t \in \mathbb{R}^{B \times N \times 256}$ 与评分头输出的各分项概率，通过公式 (2) 与公式 (8) 的软化版本计算包含惯性兼容项的 `logits` $\in \mathbb{R}^{B \times N}$，并打包返回 `DiscoUpdateRule` 所需的字典 `{logits, y, z, q, aux_pi}` 及中间变量 `{trajectories, Z_t, score_logits}`。


2. **改造 Action Encoder ϕ 为双模式可微算子:** 阶段 2：支持梯度截断模式与路径导数模式无缝切换.
修改原版 `World4Scorer` 中固定写死的 `q = phi( trajectories.detach() )` 逻辑，在 `forward_predictor(trajectories, scene_tokens, detach_traj=True)` 中引入布尔开关。当处于 **Scorer 更新阶段（Path A）** 时设置 `detach_traj=True`，复现论文公式 (1) 的稳定表征学习；当处于 **Generator 坐标微调阶段（Path B）** 时设置 `detach_traj=False`，并在动作编码器 $\phi$ 内部使用谱归一化（Spectral Normalization）或 LayerNorm 约束梯度 Lipschitz 常数，保证 $\nabla_{\tau} \hat{J}$ 平滑有界。


3. **构建混合经验回放与在线反事实标注管道:** 阶段 3：融合闭环 Rollout 序列与多模态并行结果标签.
参照 `DiscoTrainer` 的设定（如 `rollout_len=29`），在并行闭环仿真环境（如 3~4 个并行 CARLA 实例）中收集包含 `{obs, actions(selected_idx), rewards, dones, agent_outs, future_dino_emb}` 的轨迹段。同时，在每个仿真步利用轻量级几何碰撞/可行驶区域光栅查询（如 `World4Scorer` 在 Bench2Drive 闭环适配中所用的 `agent boxes + drivable-area raster` 快速评估器），在线为当前生成的全部 $N$ 条候选轨迹及 16 条词表负样本计算 6 维子项标签 $y_{t,i,m} \in \{\text{NC, DAC, DDC, TTC, EP, C}\}$，存入混合缓冲区。


4. **执行通路 A：DiscoRL 元网络逆向展开与世界模型联合更新:** 阶段 4：利用元学习规则与未来视觉锚定更新 ϕ, P, H.
从缓冲区采样轨迹序列，在 `torch.no_grad()` 下调用 `DiscoMetaNet`（逆向轨迹 LSTM + 慢变 Meta-RNN 门控）生成目标分布 $\hat{\pi}_t, \hat{y}_t, \hat{z}_t, \hat{q}_t$。开启 `detach_traj=True`，计算：① DiscoRL 的四项 KL 散度损失（掩码掉每个 Episode 的第 1 步，保留终止步）；② 所有 $N+16$ 条轨迹的在线结果二元交叉熵损失 $\mathcal{L}_{\text{out}} = \mathcal{L}_{\text{score}} + 0.5 \mathcal{L}_{\text{bank}}$；③ 实际执行轨迹 $\tau_t^{\text{exec}}$ 对应状态 $z_t^{\text{exec}}$ 对 +2.0s 真实视觉特征 $u_t^{\text{fut}}$ 的余弦损失 $\mathcal{L}_{\text{fut}}$。使用 `ClippedAdam` 更新除生成器 $G_\theta$ 外的世界模型与评分头参数。


5. **执行通路 B：冻结世界模型下的多模态与最优轨迹协同微调:** 阶段 5：沿世界模型价值流形回传连续坐标梯度.
冻结 $\phi, P, H$ 及 Disco 投影头参数，设置 `detach_traj=False`，将生成器当前输出的连续轨迹 $\tau_{t,i}$ 重新送入 $\phi \to P \to H$。以阶段 4 得到的元目标概率 $\operatorname{sg}[\hat{\pi}_{t,i}]$ 作为模态权重，联合计算：① 期望效用与 Q 值最大化项 $\mathcal{L}_{\text{RL-coord}}$；② 模态锚点信赖域与核排斥项 $\mathcal{L}_{\text{div}}$；③ 针对上一帧执行轨迹 $\pi_{t-1}$ 的可微 LQR 软惯性平滑项 $\mathcal{L}_{\text{inertial}}$。反向传播更新生成器 $G_\theta$，并使用 Polyak 平均（$\tau_{\text{ema}} = 0.9$）同步更新 DiscoRL 所需的 Target Agent。


6. **两阶段渐进式热启动与超参解耦调度:** 阶段 6：防止初期元状态震荡破坏预训练多模态分布.
在微调前 200~300 个更新步（Warm-up 期），冻结生成器 $G_\theta$（仅运行通路 A），让 `DiscoMetaNet` 的生命周期隐状态 `meta_rnn_state = (h_t, c_t)` 以及新初始化的投影层 `y_proj, z_proj, q_proj` 完成热身对齐；随后解冻通路 B，对预测器 $P$ 采用较小学习率（如 $5 \times 10^{-5}$，且将 $\mathcal{L}_{\text{fut}}$ 流入预测器的梯度按 Bench2Drive 设定缩放 $0.05$ 倍），对生成器采用受 GGN 信赖域裁剪的微调步长，实现闭环安全率与通行分数的稳步提升。


---

### 四、 核心双通路训练循环伪代码参考（PyTorch）

以下代码块展示了如何在不构建新 Agent 的前提下，在一个 `step` 内实现 [DiscoRL](https://github.com/asystemoffields/disco-torch) 元目标回传与 [World4Scorer](https://arxiv.org/html/2609.36438) 多模态连续轨迹梯度的解耦更新：

```python
def disco_world4scorer_update_step(
    agent: World4ScorerDiscoAgent,
    target_agent: World4ScorerDiscoAgent,
    meta_rule: DiscoUpdateRule,
    meta_rnn_state: tuple[torch.Tensor, torch.Tensor],
    rollout_batch: dict,
    opt_scorer: ClippedAdam,
    opt_generator: ClippedAdam,
):
    # 1. 在 no_grad 下运行 Disco103 元网络（逆向轨迹 LSTM + 慢变 Meta-RNN），获取元学习目标
    with torch.no_grad():
        target_outs = target_agent.forward_rollout(rollout_batch["obs"], detach_traj=True)
        meta_targets, next_meta_rnn_state = meta_rule.unroll_meta_net(
            rollout_batch, target_outs, meta_rnn_state
        )
        # meta_targets 包含: pi_hat [B, T, N], y_hat [B, T, 600], z_hat [B, T, 600], q_hat [B, T, 601]
        pi_weights = F.softmax(meta_targets.pi_hat, dim=-1).detach()  # [B, T, N] 多模态软权重

    # =================================================================

我已完整理解你的核心需求。为了确保我们的架构设计完全对齐，首先对你的需求及核心技术挑战复述如下：

### 一、 需求复述与核心挑战拆解

1. **核心架构目标（单智能体原位嵌入）**：
   你希望将 [World4Scorer](https://arxiv.org/html/2609.36438)（基于“生成-评分”范式与结果锚定潜在世界模型的自动驾驶规划器）直接作为唯一的策略智能体（Agent），原位嵌入到 Google DeepMind 的 [DiscoRL](https://github.com/google-deepmind/disco_rl)（[Nature 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12695655/)）元学习框架中进行闭环强化学习（RL）微调，**不额外构建独立的 RL Actor 或 Critic 网络**。
2. **核心矛盾 1：不构建新 Agent 前提下的连续轨迹梯度回传**：
   - 在原版 [World4Scorer](https://arxiv.org/html/2609.36438) 的公式 (1) 中，动作编码器对候选轨迹坐标施加了梯度截断操作 $q_{t,i} = \phi(\operatorname{sg}[\tau_{t,i}])$，导致评分损失仅能更新动作编码器 $\phi$、共享预测器 $P$ 和评分头 $H$，无法回传至多模态轨迹生成器 $G_\theta$。
   - 同时，[DiscoRL（Disco103）](https://github.com/asystemoffields/disco-torch) 的元网络 $U_\eta$ 接收离散动作维度的策略与预测张量并输出 KL 散度目标。我们需要在不引入外部独立策略网络的前提下，打通**从 DiscoRL 元目标经由世界模型评分流形回传至连续轨迹坐标 $\tau_{t,i}$ 的可微梯度链路**。
3. **核心矛盾 2：最优轨迹精调与多模态轨迹簇的持续协同优化**：
   - 若直接放开 $\operatorname{sg}[\tau_{t,i}]$ 并最大化评分，生成器极易陷入**世界模型奖励黑客（Scorer Exploitation，即向预测器盲区生成对抗性越界轨迹）**以及**模态坍缩（Mode Collapse，所有候选轨迹坍缩至单一高分轨迹，丧失多模态博弈能力）**。
   - 我们需要利用 [DiscoRL](https://github.com/google-deepmind/disco_rl) 的多动作分布目标与长期辅助预测机制，在闭环微调中同时实现**最优/精英轨迹的动力学精调**与**多模态候选轨迹簇的多样性演进**。
4. **核心矛盾 3：World4Scorer 与 DiscoRL 的深度优势互补**：
   - 充分利用 [World4Scorer](https://arxiv.org/html/2609.36438) 的**结果锚定潜在状态（Outcome-Grounded Latent State $z_{t,i}$）、未来视觉特征锚定（Observed-Future JEPA Anchor）与惯性重排序（Inertial Re-Ranking）**提供的高保真局部曲率约束（GGN 信赖域），结合 [DiscoRL](https://github.com/google-deepmind/disco_rl) 的**双时间尺度元学习规则（逆向轨迹 RNN + 跨生命周期 Meta-RNN）与自举预测能力**，克服纯监督或单步仿真评分的短视性。

### 二、 整体框架设计：World4Scorer-DiscoRL 原位深度融合架构

为了在不新建外部 Agent 的前提下融合两者，我们将 [World4Scorer](https://arxiv.org/html/2609.36438) 的 **$N$ 条动态候选轨迹池 $\mathcal{C}_t = \{\tau_{t,i}\}_{i=1}^N$** 视为状态相关的**动态动作词表（Dynamic Action Vocabulary，维度 $A = N$）**，并将共享预测器 $P$ 输出的候选潜在状态 $z_{t,i} \in \mathbb{R}^{256}$ 直接复用为 [DiscoRL](https://github.com/asystemoffields/disco-torch) 的动作条件隐状态表征。

```svg
<svg viewBox="0 0 680 304" xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)">
  <style>
    :root {
      --lumi-ink: light-dark(#000000, #e0e0e0);
      --lumi-muted: light-dark(#5f6368, #9aa0a6);
      --lumi-dim: light-dark(#f2f0f0, #242528);
      --lumi-container: light-dark(#e8e6e6, #2d2f33);
      --lumi-outline: light-dark(#727676, #9a9b9c);
      --lumi-accent-bg: light-dark(#dcf1ff, #192967);
      --lumi-primary: light-dark(#3186ff, #9dd2ff);
      --lumi-sans: 'Google Sans Flex', var(--font-family, 'Google Sans', sans-serif);
      --lumi-mono: 'Google Sans Code', ui-monospace, monospace;
    }
    text { font-weight: 400; stroke: none; }
    .t-l1 { font-family: var(--lumi-sans); font-size: 15px; fill: var(--lumi-ink); }
    .t-l2 { font-family: var(--lumi-mono); font-size: 13px; font-style: italic; fill: var(--lumi-ink); }
    .t-l4 { font-family: var(--lumi-sans); font-size: 13px; fill: var(--lumi-muted); }
    .node-step { fill: var(--lumi-dim); stroke: none; }
    .node-focal { fill: var(--lumi-accent-bg); stroke: var(--lumi-primary); stroke-width: 1.25; }
    .node-store { fill: var(--lumi-container); stroke: var(--lumi-outline); stroke-width: 1; }
    .edge-seg { fill: none; stroke: var(--lumi-ink); stroke-width: 1.3; stroke-linecap: round; stroke-dasharray: 0 4; }
    .edge-arrow { fill: none; stroke: var(--lumi-ink); stroke-width: 1.3; stroke-linecap: round; stroke-dasharray: 0 4; marker-end: url(#lumi-caret); }
  </style>
  <defs>
    <marker id="lumi-caret" viewBox="0 0 10 10" refX="7.5" refY="5" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto">
      <path d="M 3 1.2 L 7.5 5 L 3 8.8" fill="none" stroke="var(--lumi-ink)" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/>
    </marker>
  </defs>

  <rect class="node-step" x="20" y="24" width="180" height="80" rx="40"/>
  <text class="t-l1" x="110" y="55" text-anchor="middle" dominant-baseline="central">Scene &amp; Gen G_θ</text>
  <text class="t-l2" x="110" y="77" text-anchor="middle" dominant-baseline="central">s_t, N trajectories</text>

  <line class="edge-arrow" x1="208" y1="64" x2="242" y2="64"/>

  <rect class="node-focal" x="250" y="24" width="180" height="80" rx="40"/>
  <text class="t-l1" x="340" y="55" text-anchor="middle" dominant-baseline="central">JEPA Predictor P</text>
  <text class="t-l2" x="340" y="77" text-anchor="middle" dominant-baseline="central">Latent states z_{t,i}</text>

  <line class="edge-arrow" x1="438" y1="64" x2="472" y2="64"/>

  <rect class="node-step" x="480" y="24" width="180" height="80" rx="40"/>
  <text class="t-l1" x="570" y="55" text-anchor="middle" dominant-baseline="central">Scorer &amp; Heads</text>
  <text class="t-l2" x="570" y="77" text-anchor="middle" dominant-baseline="central">logits, y, z, q, aux</text>

  <line class="edge-seg" x1="570" y1="112" x2="570" y2="132"/>
  <rect data-role="edge-pill" x="522" y="140" width="96" height="20" rx="10" fill="var(--lumi-dim)"/>
  <text class="t-l2" x="570" y="150" text-anchor="middle" dominant-baseline="central">Rollout τ</text>
  <line class="edge-arrow" x1="570" y1="168" x2="570" y2="188"/>

  <rect class="node-focal" x="480" y="196" width="180" height="80" rx="40"/>
  <text class="t-l1" x="570" y="227" text-anchor="middle" dominant-baseline="central">DiscoRL MetaNet</text>
  <text class="t-l2" x="570" y="249" text-anchor="middle" dominant-baseline="central">Targets π̂, q̂, ẑ, ŷ</text>

  <line class="edge-arrow" x1="472" y1="236" x2="438" y2="236"/>

  <rect class="node-store" x="250" y="196" width="180" height="80" rx="40"/>
  <text class="t-l1" x="340" y="227" text-anchor="middle" dominant-baseline="central">Path A: Scorer</text>
  <text class="t-l4" x="340" y="249" text-anchor="middle" dominant-baseline="central">KL + Outcome + JEPA</text>

  <line class="edge-arrow" x1="340" y1="188" x2="340" y2="112"/>
  <line class="edge-arrow" x1="242" y1="236" x2="208" y2="236"/>

  <rect class="node-store" x="20" y="196" width="180" height="80" rx="40"/>
  <text class="t-l1" x="110" y="227" text-anchor="middle" dominant-baseline="central">Path B: Gen Grad</text>
  <text class="t-l4" x="110" y="249" text-anchor="middle" dominant-baseline="central">Frozen P/H + Drift</text>

  <line class="edge-arrow" x1="110" y1="188" x2="110" y2="112"/>
</svg>

```

#### 1. 无新 Agent 的张量同构映射（In-Place Isomorphic Mapping）

[DiscoRL（Disco103）](https://github.com/asystemoffields/disco-torch) 要求内层智能体的前向传播输出标准五元组字典 `(logits, y, z, q, aux_pi)`。我们无需外挂独立策略网络，直接在 [World4Scorer](https://arxiv.org/html/2609.36438) 的共享预测器 $P$ 和评分头 $H$ 上建立轻量级同构映射头：

| DiscoRL 接口张量 | 维度要求（$A=N$） | World4Scorer 原位特征源与映射机制 | 深度融合优势 |
| --- | --- | --- | --- |
| **`logits`** | $[B, N]$ | 直接采用 [World4Scorer](https://arxiv.org/html/2609.36438) 融合惯性重排序后的综合效用分：$\tilde{J}_{t,i} = (\hat{J}_{t,i} + \lambda_{\text{state}} \Psi_{t,i}) / T_{\text{temp}}$ | 将安全门控项 $\mathcal{G}=\{\text{NC, DAC, DDC}\}$、舒适/进度项 $\mathcal{A}=\{\text{TTC, EP, C}\}$ 与跨帧 LQR 兼容惩罚 $\Psi_{t,i}$ 直接转化为 RL 先验策略分布 $\pi_\theta(i \mid o_t)$ |
| **`y`** | $[B, 600]$ | 由场景全局池化特征 $\operatorname{Pool}(s_t)$ 与自车状态 $e_t$ 经单层线性投影 $W_y(\operatorname{LN}(\bar{s}_t + e_t))$ 生成 | 承接 [DiscoRL](https://pmc.ncbi.nlm.nih.gov/articles/PMC12695655/) 跨时间步的自举状态价值与未来策略熵预测 |
| **`z`** | $[B, N, 600]$ | 直接由 [World4Scorer](https://arxiv.org/html/2609.36438) 每个候选轨迹的预测器隐状态 $z_{t,i} \in \mathbb{R}^{256}$ 经投影头 $W_z(z_{t,i} + e_t)$ 映射得到 | 让 DiscoRL 的动作条件辅助预测 $\hat{z}$ 与 World4Scorer 的结果锚定状态 $z_{t,i}$ 共享同一潜在流形，消除未执行轨迹的预测盲区 |
| **`q`** | $[B, N, 601]$ | 由候选隐状态 $z_{t,i} + e_t$ 与评分头子项 logit $\boldsymbol{\ell}_{t,i} \in \mathbb{R}^6$ 拼接后，经线性层输出 601 维分类分布（2-hot 编码） | 将 World4Scorer 的单步 4s 仿真结果分 $\hat{J}_{t,i}$ 扩展为多步闭环折扣回报的 Retrace 分布估计 |
| **`aux_pi`** | $[B, N, N]$ | 利用候选集自注意力特征 $Z_t \in \mathbb{R}^{N \times 256}$ 计算双线性注意力矩阵 $\operatorname{Softmax}(Z_t W_{\text{trans}} Z_t^\top)$ | 建模执行第 $i$ 条轨迹后下一帧向 $N$ 个多模态锚点转移的帧间先验，与惯性重排序天然契合 |

#### 2. 突破 $\operatorname{sg}[\tau_{t,i}]$ 限制：双通路可微梯度路由（Dual-Pathway Gradient Routing）

若直接删去 [World4Scorer](https://arxiv.org/html/2609.36438) 公式 (1) 中的 $\operatorname{sg}[\tau_{t,i}]$，在一个反向传播步中同时更新生成器 $G_\theta$ 和预测器 $P$，会导致两个问题：① 评分损失 $\mathcal{L}_{\text{out}}$ 会强迫生成器去迁就错误的评分头预测；② 生成器会沿着预测器 $P$ 的高维盲区制造虚假高分轨迹。因此，我们设计**双通路交替/解耦梯度回传机制**：

* **通路 A：世界模型与评分器强化更新通路（保持 $\operatorname{sg}[\tau_{t,i}]$，更新 $\phi, P, H, g$ 及 Disco 投影头）**
* 在该通路上，候选轨迹坐标对生成器保持截断 $q_{t,i}^{\text{det}} = \phi(\operatorname{sg}[\tau_{t,i}])$。
* 联合损失由 [DiscoRL](https://github.com/asystemoffields/disco-torch) 的元网络目标损失与 [World4Scorer](https://arxiv.org/html/2609.36438) 的结果/未来锚定损失共同构成：

$$\mathcal{L}_{\text{Scorer}} = \underbrace{D_{\text{KL}}(\hat{\pi}_t \,\|\, \pi_\theta) + D_{\text{KL}}(\hat{y}_t \,\|\, y_\theta) + D_{\text{KL}}(\hat{z}_{t,i^\star} \,\|\, z_{\theta,i^\star}) + D_{\text{KL}}(\hat{q}_{t,i^\star} \,\|\, q_{\theta,i^\star})}_{\text{DiscoRL 元学习更新规则目标 }\mathcal{L}_{\text{Disco}}} + \lambda_{\text{out}} \mathcal{L}_{\text{out}} + \lambda_{\text{fut}} \mathcal{L}_{\text{fut}}$$


* **核心物理意义**：[World4Scorer](https://arxiv.org/html/2609.36438) 的 Proposition 1 证明了未来视觉监督 $\mathcal{L}_{\text{fut}}$（+2.0s DINOv2/BEV 特征余弦对齐）与多候选结果监督 $\mathcal{L}_{\text{out}}$ 能将参数局部的广义高斯-牛顿（GGN）曲率矩阵增强为 $G = G_{\text{out}} + \lambda_{\text{fut}} G_{\text{fut}}$，从而严格压缩未执行候选轨迹之间的分数敏感度半径 $\rho_{ij}(G)$。这为通路 B 提供了**平滑、抗欺骗且具备真实物理因果的梯度场**。


* **通路 B：多模态轨迹生成器路径导数回传通路（开启坐标梯度 $\nabla_{\tau_{t,i}}$，冻结 $\phi, P, H$ 参数）**
* 在更新轨迹生成器 $G_\theta$ 时，我们将 $\phi, P, H$ 视为**已校准的可微物理价值场（Differentiable Outcome-Grounded Critic Field）**，临时关闭其参数梯度（`requires_grad_(False)`），但开启对输入轨迹坐标 $\tau_{t,i} = G_\theta(s_t, e_t, a_i)$ 的计算图：

$$q_{t,i}^{\text{grad}} = \phi(\tau_{t,i}), \quad z_{t,i}^{\text{grad}} = P_{\text{frozen}}(Q_t^{\text{grad}}, \operatorname{sg}[s_t]), \quad \hat{J}_{t,i}^{\text{grad}} = H_{\text{frozen}}(z_{t,i}^{\text{grad}} + e_t)$$


* 此时，[DiscoRL](https://github.com/google-deepmind/disco_rl) 元网络给出的目标策略分布 $\hat{\pi}_t \in \Delta^{N-1}$ 与分类动作价值期望 $\bar{Q}_{t,i} = \sum_k v_k \hat{q}_{t,i,k}$ 将作为**模态加权系数**，沿着雅可比矩阵 $\frac{\partial \hat{J}_{t,i}^{\text{grad}}}{\partial z_{t,i}} \frac{\partial z_{t,i}^{\text{grad}}}{\partial q_{t,i}} \frac{\partial \phi(\tau_{t,i})}{\partial \tau_{t,i}} \frac{\partial \tau_{t,i}}{\partial \theta_G}$ 直接回传至生成器 $G_\theta$。



#### 3. 多模态轨迹持续演化与最优轨迹精调的协同机制

为了在通路 B 的连续坐标更新中**既精调最优轨迹，又防止 $N$ 条多模态轨迹坍缩为同一条轨迹**，我们将生成器总损失 $\mathcal{L}_{\text{Gen}}$ 设计为四项协同机制：

1. **DiscoRL 元分布加权的多模态梯度牵引（Meta-Distribution Weighted Coordinate Ascent）**：
* 不同于传统 RL 只对执行的单条动作 $i_t^\star$ 回传策略梯度，[DiscoRL](https://github.com/asystemoffields/disco-torch) 的 `pi_conv` 头针对所有 $N$ 个候选动作输出了完整的目标分布 $\hat{\pi}_t = [\hat{\pi}_{t,1}, \dots, \hat{\pi}_{t,N}]$。
* 我们对所有 $N$ 条候选轨迹按其元目标概率 $\hat{\pi}_{t,i}$（或 Top-$K$ 精英模态掩码 $\mathcal{E}_t$）加权最大化其世界模型效用分与元价值预测：

$$\mathcal{L}_{\text{RL-coord}} = -\sum_{i=1}^N \operatorname{sg}[\hat{\pi}_{t,i}] \cdot \left( \hat{J}_{t,i}^{\text{grad}} + \eta_q \mathbb{E}[q_{\text{frozen}}(z_{t,i}^{\text{grad}})] \right)$$


* **效果**：高优模态（如最优超车或左转轨迹）获得最大的 $\hat{\pi}_{t,i}$ 权重，从而在连续坐标空间进行高强度安全与舒适度精调；次优但合理的备选模态同样获得按比例分配的局部梯度修正，实现全模态同步演进。


2. **锚点拓扑绑定与多模态漂移排斥场（Anchor-Tethered Drift & Diversity Preservation）**：
* 为彻底杜绝次优模态向最优模态坍缩，利用多模态生成器的先验锚点簇 $\{a_i\}_{i=1}^N$（或分簇中心）施加**模态归属信赖域（Voronoi Mode Trust-Region）**与**核排斥漂移项（Repulsive Drift Field）**：

$$\mathcal{L}_{\text{div}} = \lambda_{\text{anchor}} \sum_{i=1}^N \max\left(0, \|\tau_{t,i} - a_i\|_2 - r_{\text{mode}}\right)^2 + \lambda_{\text{rep}} \sum_{i=1}^N \sum_{j \in \mathcal{N}(i)} \exp\left(-\frac{\|\tau_{t,i} - \operatorname{sg}[\tau_{t,j}]\|_2^2}{2\sigma_d^2}\right)$$


* **效果**：每条候选轨迹只能在自身负责的拓扑意图邻域（半径 $r_{\text{mode}}$）内沿着 $\nabla_{\tau} \hat{J}_{t,i}^{\text{grad}}$ 寻找局部最优解，而局部高斯排斥核确保同一意图簇内的速度/横向微调曲线保持空间张力。


3. **惯性重排序的可微动力学正则（Differentiable LQR Inertial Continuity Loss）**：
* 原版 [World4Scorer](https://arxiv.org/html/2609.36438) 的惯性重排序 $\Psi_{t,i} = \log(0.01 + 0.99 c_{\text{EC}}(\pi_{t-1}, \tau_{t,i}))$ 是一个不可微的二值阶跃函数（解决了 71.3% 的帧间分数-连续性冲突，将 NAVSIM-v2 的扩展舒适度 EC 从 77.0 提升至 92.8）。
* 在 RL 微调中，我们将上一帧选定轨迹 $\pi_{t-1}$ 与当前最优/精英候选轨迹 $\tau_{t,i}$ 在公共时间窗（如重叠的 3.5s 窗口）上的位置、加速度与加加速度（Jerk）差分构建为**可微软惯性损失**：

$$\mathcal{L}_{\text{inertial}} = \sum_{i \in \mathcal{E}_t} \operatorname{sg}[\hat{\pi}_{t,i}] \cdot \left( w_a \|\ddot{\tau}_{t,i}^{[0:H_c]} - \ddot{\pi}_{t-1}^{[\Delta t:H_c+\Delta t]}\|_2^2 + w_j \|\dddot{\tau}_{t,i}^{[0:H_c]} - \dddot{\pi}_{t-1}^{[\Delta t:H_c+\Delta t]}\|_2^2 \right)$$


* 这使得生成器在源头上直接生成满足跨帧动力学连续性的轨迹，避免闭环高频重规划时的方向盘抖动。


4. **反事实负样本库（Counterfactual Bank）与胜者全得锚定（$\mathcal{L}_{\text{WTA}}$）防越界约束**：
* 保留小权重的专家/历史高回报轨迹 $\mathcal{L}_{\text{WTA}}$（仅作用在距离参考轨迹最近的单个候选上），并在通路 A 中持续混入 [World4Scorer](https://arxiv.org/html/2609.36438) 的 16 条扰动负样本库轨迹（$\mathcal{L}_{\text{bank}}$），防止生成器在连续梯度上升时将轨迹推入预测器未见过的 OOD 区域。



### 三、 实施步骤与工程落地路线

以下为将该融合框架在 PyTorch 与闭环仿真器（如 CARLA / Bench2Drive 或 NAVSIM 闭环环境）中落地的 6 个标准阶段：

1. **封装 World4ScorerDiscoAgent 统一智能体接口:** 阶段 1：原位对接 Disco103 张量协议，零新增独立 Agent.
在现有 `World4Scorer` 模型类中新增三个轻量级投影层：`y_proj: Linear(256, 600)`、`z_proj: Linear(256, 600)` 与 `q_proj: Linear(256 + 6, 601)`。前向传播时，提取预测器 $P(Q_t, s_t)$ 输出的候选状态矩阵 $Z_t \in \mathbb{R}^{B \times N \times 256}$ 与评分头输出的各分项概率，通过公式 (2) 与公式 (8) 的软化版本计算包含惯性兼容项的 `logits` $\in \mathbb{R}^{B \times N}$，并打包返回 `DiscoUpdateRule` 所需的字典 `{logits, y, z, q, aux_pi}` 及中间变量 `{trajectories, Z_t, score_logits}`。


2. **改造 Action Encoder ϕ 为双模式可微算子:** 阶段 2：支持梯度截断模式与路径导数模式无缝切换.
修改原版 `World4Scorer` 中固定写死的 `q = phi(trajectories.detach())` 逻辑，在 `forward_predictor(trajectories, scene_tokens, detach_traj=True)` 中引入布尔开关。当处于 **Scorer 更新阶段（Path A）** 时设置 `detach_traj=True`，复现论文公式 (1) 的稳定表征学习；当处于 **Generator 坐标微调阶段（Path B）** 时设置 `detach_traj=False`，并在动作编码器 $\phi$ 内部使用谱归一化（Spectral Normalization）或 LayerNorm 约束梯度 Lipschitz 常数，保证 $\nabla_{\tau} \hat{J}$ 平滑有界。


3. **构建混合经验回放与在线反事实标注管道:** 阶段 3：融合闭环 Rollout 序列与多模态并行结果标签.
参照 `DiscoTrainer` 的设定（如 `rollout_len=29`），在并行闭环仿真环境（如 3~4 个并行 CARLA 实例）中收集包含 `{obs, actions(selected_idx), rewards, dones, agent_outs, future_dino_emb}` 的轨迹段。同时，在每个仿真步利用轻量级几何碰撞/可行驶区域光栅查询（如 `World4Scorer` 在 Bench2Drive 闭环适配中所用的 `agent boxes + drivable-area raster` 快速评估器），在线为当前生成的全部 $N$ 条候选轨迹及 16 条词表负样本计算 6 维子项标签 $y_{t,i,m} \in \{\text{NC, DAC, DDC, TTC, EP, C}\}$，存入混合缓冲区。


4. **执行通路 A：DiscoRL 元网络逆向展开与世界模型联合更新:** 阶段 4：利用元学习规则与未来视觉锚定更新 ϕ, P, H.
从缓冲区采样轨迹序列，在 `torch.no_grad()` 下调用 `DiscoMetaNet`（逆向轨迹 LSTM + 慢变 Meta-RNN 门控）生成目标分布 $\hat{\pi}_t, \hat{y}_t, \hat{z}_t, \hat{q}_t$。开启 `detach_traj=True`，计算：① DiscoRL 的四项 KL 散度损失（掩码掉每个 Episode 的第 1 步，保留终止步）；② 所有 $N+16$ 条轨迹的在线结果二元交叉熵损失 $\mathcal{L}_{\text{out}} = \mathcal{L}_{\text{score}} + 0.5 \mathcal{L}_{\text{bank}}$；③ 实际执行轨迹 $\tau_t^{\text{exec}}$ 对应状态 $z_t^{\text{exec}}$ 对 +2.0s 真实视觉特征 $u_t^{\text{fut}}$ 的余弦损失 $\mathcal{L}_{\text{fut}}$。使用 `ClippedAdam` 更新除生成器 $G_\theta$ 外的世界模型与评分头参数。


5. **执行通路 B：冻结世界模型下的多模态与最优轨迹协同微调:** 阶段 5：沿世界模型价值流形回传连续坐标梯度.
冻结 $\phi, P, H$ 及 Disco 投影头参数，设置 `detach_traj=False`，将生成器当前输出的连续轨迹 $\tau_{t,i}$ 重新送入 $\phi \to P \to H$。以阶段 4 得到的元目标概率 $\operatorname{sg}[\hat{\pi}_{t,i}]$ 作为模态权重，联合计算：① 期望效用与 Q 值最大化项 $\mathcal{L}_{\text{RL-coord}}$；② 模态锚点信赖域与核排斥项 $\mathcal{L}_{\text{div}}$；③ 针对上一帧执行轨迹 $\pi_{t-1}$ 的可微 LQR 软惯性平滑项 $\mathcal{L}_{\text{inertial}}$。反向传播更新生成器 $G_\theta$，并使用 Polyak 平均（$\tau_{\text{ema}} = 0.9$）同步更新 DiscoRL 所需的 Target Agent。


6. **两阶段渐进式热启动与超参解耦调度:** 阶段 6：防止初期元状态震荡破坏预训练多模态分布.
在微调前 200~300 个更新步（Warm-up 期），冻结生成器 $G_\theta$（仅运行通路 A），让 `DiscoMetaNet` 的生命周期隐状态 `meta_rnn_state = (h_t, c_t)` 以及新初始化的投影层 `y_proj, z_proj, q_proj` 完成热身对齐；随后解冻通路 B，对预测器 $P$ 采用较小学习率（如 $5 \times 10^{-5}$，且将 $\mathcal{L}_{\text{fut}}$ 流入预测器的梯度按 Bench2Drive 设定缩放 $0.05$ 倍），对生成器采用受 GGN 信赖域裁剪的微调步长，实现闭环安全率与通行分数的稳步提升。


### 四、 核心双通路训练循环伪代码参考（PyTorch）

以下代码块展示了如何在不构建新 Agent 的前提下，在一个 `step` 内实现 [DiscoRL](https://github.com/asystemoffields/disco-torch) 元目标回传与 [World4Scorer](https://arxiv.org/html/2609.36438) 多模态连续轨迹梯度的解耦更新：

```python
def disco_world4scorer_update_step(
    agent,
    target_agent,
    meta_rule,
    meta_rnn_state,
    rollout_batch: dict,
    opt_scorer,
    opt_generator,
):
    # 1. 在 no_grad 下运行 Disco103 元网络（逆向轨迹 LSTM + 慢变 Meta-RNN），获取元学习目标
    with torch.no_grad():
        target_outs = target_agent.forward_rollout(rollout_batch["obs"], detach_traj=True)
        meta_targets, next_meta_rnn_state = meta_rule.unroll_meta_net(
            rollout_batch, target_outs, meta_rnn_state
        )
        # meta_targets 包含: pi_hat [B, T, N], y_hat [B, T, 600], z_hat [B, T, 600], q_hat [B, T, 601]
        pi_weights = torch.softmax(meta_targets.pi_hat, dim=-1).detach()  # [B, T, N] 多模态软权重

    # =========================================================================
    # 2. 通路 A (Path A): 更新世界模型与评分器 (phi, P, H, g, Disco 投影头)，截断轨迹梯度
    # =========================================================================
    opt_scorer.zero_grad()
    scorer_outs = agent.forward_rollout(rollout_batch["obs"], detach_traj=True)
    
    # (a) DiscoRL 元规则 KL 损失 (掩码掉每个 Episode 的初始步，保留终止步)
    loss_disco = meta_rule.compute_kl_losses(scorer_outs, meta_targets, rollout_batch["first_step_mask"])
    # (b) World4Scorer 候选集 + 16 条负样本库的结果锚定 BCE 损失 (公式 5 & 9)
    loss_outcome = agent.compute_outcome_loss(scorer_outs, rollout_batch["sim_outcome_labels"])
    # (c) 执行轨迹的 +2.0s 真实视觉特征 JEPA 余弦对齐损失 (公式 4，支撑 GGN 局部曲率约束)
    loss_future = agent.compute_jepa_future_loss(scorer_outs["z_exec"], rollout_batch["future_dino_emb"])
    
    loss_path_a = loss_disco + loss_outcome + 0.1 * loss_future
    loss_path_a.backward()
    opt_scorer.step()  # ClippedAdam: Adam 缩放 -> 逐元素裁剪至 [-1, 1] -> 乘以 lr

    # =========================================================================
    # 3. 通路 B (Path B): 冻结世界模型参数，开启 detach_traj=False 回传连续轨迹梯度至生成器 G_theta
    # =========================================================================
    opt_generator.zero_grad()
    agent.set_scorer_requires_grad(False)  # 仅冻结 phi, P, H 参数，保留对输入轨迹 tau 的计算图
    
    gen_outs = agent.forward_rollout(rollout_batch["obs"], detach_traj=False)
    tau_pred = gen_outs["trajectories"]   # [B, T, N, H_poses, 3] 携带生成器梯度
    j_scores = gen_outs["utility_scores"] # [B, T, N] World4Scorer 公式 (2) 效用分
    q_values = gen_outs["expected_q"]     # [B, T, N] 601-bin 分类 Q 值期望
    
    # (a) DiscoRL 元目标分布加权的多模态连续梯度提升 (兼顾最优轨迹精调与备选模态提升)
    loss_rl_coord = -torch.sum(pi_weights * (j_scores + 0.5 * q_values), dim=-1).mean()
    # (b) 模态锚点信赖域与核排斥漂移损失 (防止多模态轨迹向单一最优轨迹坍缩)
    loss_diversity = agent.compute_anchor_drift_repulsion_loss(tau_pred, agent.anchors)
    # (c) 跨帧 LQR 可微软惯性连续性损失 (将公式 8 的硬阈值转化为可微二阶/三阶导数平滑项)
    loss_inertial = agent.compute_soft_inertial_loss(tau_pred, rollout_batch["prev_selected_plan"], pi_weights)
    
    loss_path_b = loss_rl_coord + loss_diversity + loss_inertial
    loss_path_b.backward()
    opt_generator.step()
    agent.set_scorer_requires_grad(True)

    # 4. Polyak 软更新 Target Agent (coeff = 0.9)
    update_target_network(agent, target_agent, coeff=0.9)
    return next_meta_rnn_state

```