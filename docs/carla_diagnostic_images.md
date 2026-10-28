# 训练中的 CARLA 场景诊断图

诊断图使用现有 BEV 观测，不创建相机、不改动训练算法。默认关闭；在 `configs/agent/dreamer.yaml` 中设置 `diagnostic_interval`，或在命令行覆盖：

```bash
python dreamer.py train_envs=b2d_town12 \
  agent.dreamer.env_wrapper.kwargs.diagnostic_interval=100 \
  --logdir /absolute/path/to/run
```

`0` 表示关闭，正整数 `N` 表示每个环境累计执行 N 次策略步保存一张；计数跨 episode，reset 时的同步步不计入。测试入口也使用相同配置：

```bash
python dreamer_test.py train_envs=b2d_town15 \
  agent.dreamer.env_wrapper.kwargs.diagnostic_interval=100 \
  test_logdir=/absolute/path/to/run test_episodes=10
```

图片保存在 HR 项目目录下的 `outputs/carla_diagnostics/`，不同进程和 episode 分目录，避免并行训练相互覆盖。保存次数随训练时长增加；长时间训练应根据磁盘空间调整间隔并自行清理历史图片。

图片左侧为环境的 BEV，黄色线是 HR 当前导航参考路线，红点是自车，青色编号是检测范围内的周车；右侧记录场景和地图、控制、速度、路线进度及车辆距离与速度。车辆检测有范围和数量上限，图中列出的车辆不等于全地图所有车辆。BEV 不是相机图，也不是 HRSSM 想象轨迹或官方 Bench2Drive 评分。

非采样步不进行诊断查询和图片编码；采样步会额外查询场景状态并同步编码、写盘，因此开销取决于间隔、车流和磁盘性能。文件写入失败会记录警告，不会改变训练数据或中断训练。请在实际机器上观察训练吞吐量后调整间隔。
