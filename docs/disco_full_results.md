# World4Scorer 与 DiscoRL 全量闭环实验

## 分数口径

[World4Scorer](https://github.com/World4Scorer/World4Scorer) 公布的带路线目标点 epoch 14 权重在 Bench2Drive-220 上的 Driving Score 为 73.27，成功率为 46.36%。远程基础权重的 SHA-256 为 `ed3f61a9ac850627c07bbf1d37cc0a9e123d5b41a9c1cecefe820644e14aff5b`。本地复测的开发集分数与公开的测试集分数分开报告。

使用 [Bench2Drive 的汇总口径](https://github.com/Thinklab-SJTU/Bench2Drive/blob/main/tools/merge_route_json.py)，Driving Score 为每条路线完成百分比与违章系数相乘后的等权平均。成功率要求完成且除最低速度事件外无违章。完整测试需有 220 条唯一匹配记录。每条路线只计一次，正常未完赛和 4,000 帧上限保留，仿真故障另行记录。每轮选模只看完整 dev20，若同分则保留较早的模型。

原始测试 XML 的 SHA-256 为 `ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88`，Git blob 为 `39aad7737570eb0d0046ee35aba204d05fb87484`。训练集和开发集各自使用单独的 XML。脚本不向智能体提供评测期间的官方判据和交互体标签，评测保持原四相机、路线目标点、导航先验与 PID 控制。CARLA 0.9.15 使用单独的非 root 用户，学习器和评测器使用 `plan`。

## 调试和修订

- [初期双图短测](disco_validation.md) 后段历史动作脱离当前 Top-8 的比例较高。正式配置降低学习率，缩短回放历史，限制残差范围，并在相同候选上参考冻结的预训练评分器。见[学习公式及参数](disco_planner.md)。
- 在训练路线 15612 验证 2 Hz 训练相机与 20 Hz 控制同步。共 190 个转移、12 次 Path A 和 11 次 Path B。19 个包含等待的前瞻窗口均未提供进展标签，8 个确认等待的静止步获得豁免。冻结参数逐张量一致，训练模型和部署模型在 12 组模拟特征上给出相同的贪心选择。该检查验证接口和更新路径。
- `disco_full_v1` 为排错批次，在预热第 54 步退出。施工绕行路线 30008 发生静态物碰撞，完成度为 33.36%，DS 为 21.684。现场记录中，警示牌距车约 3.88 米，原交互体筛选漏掉了它。另发现在线碰撞标签对车体中心重复前移。修订后训练标签覆盖静态障碍、排除地下参与体，碰撞扣分按新增官方事件计次，执行槽的 Q 使用真实回报。正式实验 `disco_full_v2` 从发布的 epoch 14 重新初始化，排错批次不参与选模。
- 使用默认三分片参数独立重建后，训练、开发主表和三份分片与仓库文件逐字节匹配。官方测试集未参与参数选择。

## 复现与核对

参见[运行指南](disco_run.md)。训练入口为 `bench2drive/run_b2d_disco_full.sh`，测试入口为 `bench2drive/run_b2d_disco_220.sh`，一键执行为 `bench2drive/run_b2d_disco_all.sh`。远程输出目录为 `/root/dreamerv3-carla/bench2drive/runs/disco_rl/`。
