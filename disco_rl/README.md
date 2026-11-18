# DiscoRL — PyTorch 版

本目录已迁移为 PyTorch 实现。模型加载、推理、策略训练和更新规则的元训练不需要安装或导入 JAX、jaxlib、Haiku、Optax、RLax、Chex、Distrax 或 JMP。

`checkpoint/disco_103.npz` 是 **Disco103 学习更新规则的元网络权重**，不是已经训练好的环境策略。使用该规则训练策略时，策略从随机权重开始；元训练则继续优化这份更新规则权重。原始 `.npz` 文件保留不变，可以直接加载。

## 安装

Python 3.10+，PyTorch 2.0+。在已安装合适 CPU/CUDA 版 PyTorch 的环境中执行：

```bash
cd /home/syk/workspace/World4Scorer
python -m pip install -e ./disco_rl
```

运行依赖只有 `torch`、`numpy`、`dm-env`、`ml-collections`。后两者保留原有环境规范和配置接口，与 JAX 无关。

## 直接加载原始权重

```python
from disco_rl.agent import get_settings_disco
from disco_rl.update_rules.disco import DiscoUpdateRule

rule = DiscoUpdateRule(**get_settings_disco().update_rule)
params, recurrent_state = rule.load_checkpoint(
    "/home/syk/workspace/World4Scorer/disco_rl/checkpoint/disco_103.npz",
    device="cpu",  # 可改为 "cuda"
)
print(sum(p.numel() for p in params.values()))  # 754778

# 可选：保存为标准 PyTorch state_dict；无需预先转换即可训练。
rule.save_checkpoint("disco_103_torch.pt")
# rule.load_checkpoint("disco_103_torch.pt")
```

加载器逐项校验全部 42 个数组的名称、形状及有限值，将线性层权重转置、核大小为 1 的卷积转换为等价线性层。循环单元保留原检查点的 IGFO 门顺序、遗忘门 +1 偏置、反向轨迹处理及跨更新的循环状态。没有使用动态导入或模拟原框架的兼容层。

`rule.meta_net` 是可直接使用 `parameters()`、`state_dict()`、`to(device)` 的 `torch.nn.Module`。前向接口为：

```python
meta_out, next_state = rule.meta_net(inputs, recurrent_state)
```

`inputs` 使用 `disco_rl.types.UpdateRuleInputs`：奖励和终止标记为 `[T, B]`，观测、动作及策略输出包含引导步，前两维为 `[T+1, B]`。正常训练通过 `Agent.learner_step` 构造价值相关输入，无需手工填充。

## 使用 Disco103 训练策略

提供 Catch 环境作为完整可运行示例：

```bash
python -m disco_rl.train \
  --checkpoint /home/syk/workspace/World4Scorer/disco_rl/checkpoint/disco_103.npz \
  --mode agent --steps 1000 --batch-size 8 --unroll-length 16 \
  --device cpu --output disco_agent.pt
```

该模式固定 Disco103 权重，更新策略及动作条件价值预测。日志输出损失、梯度范数、完成的 episode 数与本次采样的平均回报。`--device cuda` 可指定 CUDA；模型、策略与张量环境会放到指定设备。

## 继续训练 Disco103 更新规则

```bash
python -m disco_rl.train \
  --checkpoint /home/syk/workspace/World4Scorer/disco_rl/checkpoint/disco_103.npz \
  --mode meta --steps 100 --meta-unroll 2 \
  --batch-size 8 --unroll-length 16 --meta-learning-rate 0.0001 \
  --output disco_meta.pt
```

每次外层更新先执行 `--meta-unroll` 次可微策略更新，再采集新的轨迹，以独立价值网络提供的优势计算策略梯度目标，将梯度传回 Disco103。内部 Adam 保留分母停止梯度的原有语义。各外层更新之间截断计算图，保留策略、优化器、目标网络与循环状态。`--from-scratch` 可以随机初始化更新规则；此时不要同时指定 `--checkpoint`。

这是单个 Catch 任务上的元训练示例，并非原论文大规模、多任务训练流程的复现。迁移没有将 World4Scorer 的驾驶数据、奖励或策略接口接入 Catch；接入自定义任务时使用 `Agent` 和环境接口。

## 保存与恢复训练

```bash
python -m disco_rl.train --mode agent --steps 100 \
  --batch-size 8 --resume disco_agent.pt --output disco_agent.pt

python -m disco_rl.train --mode meta --steps 100 --meta-unroll 2 \
  --batch-size 8 --resume disco_meta.pt --output disco_meta.pt
```

`--steps` 表示本次追加的更新次数。恢复时保持相同的模式和 batch size；要复现连续训练，也应保持相同的 unroll 参数。训练检查点保存策略、策略优化器、更新规则权重、目标网络、统计量、循环状态、环境状态及随机数状态；元训练还保存外层优化器和价值网络。使用 `torch.load(..., weights_only=True)` 读取。

只提取训练后的 Disco 更新规则时，可以直接调用 `rule.load_checkpoint("disco_meta.pt")`；若要恢复整个训练过程，使用 `--resume`。

## 验证

在项目父目录运行，不需要额外安装测试框架：

```bash
cd /home/syk/workspace/World4Scorer
python -m unittest discover -s disco_rl/tests -v
```

测试覆盖：

- 显式禁止旧框架导入，并导入所有运行模块、执行完整策略训练。
- 对原始 `.npz` 使用独立 NumPy 实现，核对非零循环状态、终止标记和连续三轮元网络输出。
- 权重格式与形状检查、PyTorch 权重往返保存、训练恢复后下一步更新一致性。
- 两步内部更新后全部 42 个元参数的梯度连通性、有限性及各子网络的参数更新。
- LSTM 一阶及二阶梯度检查，固定目标与可微目标的内部更新数值一致性。
- Actor-Critic、Policy Gradient、独立价值网络、Retrace、分布价值及两种环境路径。

已在 CPU、PyTorch 2.6.0 上验证。NumPy 对照的最大绝对误差为约 `3.1e-6`；另完成了 100 次策略更新、连续元训练和保存后恢复检查。CUDA 设备及多进程分布式训练在本次环境中未验证。验证说明代码与梯度路径可用，不代表复现论文的最终性能。

## 目录与接口

- `networks/`：策略 MLP、动作条件 LSTM、Disco 元网络和检查点加载。
- `update_rules/`：Disco、Actor-Critic、Policy Gradient 与输入变换。
- `value_fns/`：V-trace、Retrace、分布价值转换和独立价值网络。
- `agent.py`：显式参数的策略训练；`is_meta_training=True` 保留高阶梯度。
- `optimizers.py`：可微 Adam；普通训练每步分离计算图。
- `environments/`：CPU 环境及 PyTorch 批量环境。历史名称 `jittable_envs`、`CatchJittableEnvironment` 保留以方便迁移，新名称为 `CatchTorchEnvironment`。
- `train.py`：策略训练、元训练及检查点恢复命令。

随机种子接口改用整数或 `torch.Generator`；数组改用 `torch.Tensor`，状态改用标准 dataclass/NamedTuple。网络参数字典使用 PyTorch 的命名格式。`batch_axis_name` 非空时要求事先初始化 `torch.distributed`；跨设备分片返回每设备一个张量树，合并使用 `gather_from_devices`。原有编译与映射调用需要由调用方改为 PyTorch 调用。

## 原项目与许可证

本代码改编自 Google DeepMind 的 [DiscoRL](https://github.com/google-deepmind/disco_rl)。保留原始代码的 Apache-2.0 许可与版权声明；原始权重等非代码材料遵循原项目的 CC-BY-4.0 声明。详见 `LICENSE` 与上游项目。

```bibtex
@Article{DiscoRL2025,
  author = {Oh, Junhyuk and Farquhar, Greg and Kemaev, Iurii and Calian, Dan A. and Hessel, Matteo and Zintgraf, Luisa and Singh, Satinder and van Hasselt, Hado and Silver, David},
  journal = {Nature},
  title = {Discovering State-of-the-art Reinforcement Learning Algorithms},
  year = {2025},
  doi = {10.1038/s41586-025-09761-x}
}
```
