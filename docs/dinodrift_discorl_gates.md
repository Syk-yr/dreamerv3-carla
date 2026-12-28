# DinoDrift-HR × DiscoRL V5 上线门禁

2026-12-28 在 westd 的 48 GiB RTX 4090 上测试，代码版本 `df6bb27`。这些结果验证回放、更新路径和开销。闭环效果单独记录在开发集和官方评测表中。

## 资产与复现

- `origin/HR` 的 `0e132f4` 已包含 westc 的 4 个补丁。传感器代理完全一致，测试文件多了路径容错，评测入口和配置保留了原有的 latent MPC。westc 的补丁另存共享盘。
- 学生权重先加载 428 个 state_dict 条目，再叠加 82 个 EMA 条目。剥离训练头后载入 411 个条目，核心缺失和多余均为 0。HR-v2 使用独立 1.2M 教师，`condition_on_belief=false`。
- 20 次单帧 BF16 计时之前先预热 3 次。原版 infer_step 中位数 42.10 ms，峰值已分配 411 MiB。候选、物理分、Q 和安全分形状正确且值有限。
- DiscoRL 83/83 通过，DinoDrift 20/20 通过。hr 环境的 pytest 9.2.0 在收集前遇到 NodeId 错误。独立使用 pytest 8.3.5 并显式提供 HR 和视觉资产。
- 在仓库根目录使用 hr 环境。下列命令不需要 CARLA 服务。

```bash
export R=/root/autodl-fs/HR-discorl-dinodrift
export A=/root/autodl-fs/b2d_eval_220/assets
export DINODRIFT_HR_DIR="$A/HR-v2-multitown"
export DINODRIFT_VISUAL_WARMSTART="$A/stage2_hrv2_1.2m_v3_seq4_best_loss.ckpt"
python -m agent.dino_drift_hr.scripts.check_stage2
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$R/tools/pytest8:$PWD" python -m pytest -q agent/dino_drift_hr/tests/test_dino_drift_hr.py
python -m unittest discover -s discorl/tests -v
for scope in final_layer last_block; do
  for extra in false true; do
    python train_discorl.py check planner=dinodrift discorl=v5_dinodrift mode=meta use_maneuvers=$extra agent.dinodrift.kwargs.tune_scope=$scope
  done
done
python -m discorl.benchmark_dinodrift
python -m discorl.benchmark_dinodrift use_maneuvers=true
```

## 二阶更新与回放

| 动作数 | 解冻范围 | 连通张量 | 最大 rho 误差 | 生成器更新范数 | XY 最大变化 m | XY 元梯度范数 | CUDA 保留 MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 20 | final_layer | 56/56 | 0 | 0.00935 | 0.0581 | 3.59e-5 | 340 |
| 23 | final_layer | 56/56 | 0 | 0.00980 | 0.0680 | 2.91e-5 | 342 |
| 20 | last_block | 56/56 | 7.15e-7 | 0.02238 | 0.1463 | 1.32e-4 | 426 |
| 23 | last_block | 56/56 | 2.38e-7 | 0.01908 | 0.1352 | 9.42e-5 | 428 |

在真实模型、合成观测特征与合成反馈上同时反转奖励和反事实分，比较一次 Adam 更新。20 轨的选轨头、校准项和生成器余弦分别为 −0.954、−0.833、−0.992。23 轨分别为 −0.939、−0.999、−0.996。World4Scorer V4 单独回归，56/56 连通，rho 误差 9.54e-7。

## 运行开销

| 配置 | 缓存字节/帧 | 预处理后单帧在线 ms | 规划器 100 帧 ms | 带策略头 100 帧 ms |
|---|---:|---:|---:|---:|
| 20 轨 H30 | 67760 | 39.29 | 1.29 | 1.94 |
| 23 轨 H30 | 126128 | 42.83 | 1.30 | 5.30 |
| 20 轨 H30 last_block | 101552 | 40.43 | 2.31 | 2.97 |
| 20 轨 H15 | 67760 | 34.82 | 1.29 | 1.94 |

表中为 30 次同步计时的中位数。单帧输入为预处理后的四目张量，回放为同一帧复制 100 次并保留梯度的前向。未计传感器、仿真器、反向或磁盘耗时。100 帧低于 1.5 ms 仅适用于默认解冻范围的规划器。实际解冻的生成器参数量为 233868 和 1160844。

## 关键实现选择

- 初始化重现同一 V5 原生先验。历史 FINAL_220 使用原始对数标准差和低速门控，需另设同路线对照。不能将稳健先验本身的改变归为训练收益。
- 两种动作空间都计算零奖励参照。非负风险门控在零点保留单侧梯度，更新后投影，单独使用与校准项相同的 0.015 学习率。目标 KL 在 Adam 归一化后缩放实际 actor 步长。此软约束不保证单调提升。
- 12×9 可行驶网格和横穿裕度限训练使用。网格外没有地图标签。评分是短程近似，只有执行轨迹具有真实闭环反馈。
- 当前 HR 训练集仅提供 Town03、12、13、15 的多城 XML。保持 Town03 开发集和 Town13 验证集隔离。未经授权不把官方评测路线转作训练。
