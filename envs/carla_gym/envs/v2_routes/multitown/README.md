# HR 多城市训练路线

训练使用 CARLA 0.9.15 和 HR 的场景生成器。来源为原 HR 的 `train.xml` 和 [LEAD 专家采集路线](https://github.com/kesai-labs/lead/tree/ec2e2533df2c53d5cf5fd72fae6563e886529577/src/lead/routes/data_routes)。LEAD 的许可见 `LEAD-LICENSE`。`sources.csv` 记录了原文件、原始 ID、HR 场景类型和路径摘要。这里使用的是路线定义，未使用专家动作。

从 `/root/HR` 运行以下命令可重新生成 XML 和清单。LEAD 版本为 `ec2e2533df2c53d5cf5fd72fae6563e886529577`。

```bash
python -m envs.carla_gym.envs.bench2drive.multitown_routes --carla-root /root/autodl-tmp/HR_CARLA_0.9.15 --lead-root /path/to/lead
```

官方 Bench2Drive 220 条、HR 的 `eval.xml` 与 `probe.xml` 只用于排除重叠。在同一地图内，候选触发点与保留触发点间距须达到 20 米。若采样点在距保留路线 2.5 米内连续覆盖约 15 米，则剔除该候选。路口交叉及零散短路段仍可能共享。各城保留少量无专用场景参与者的路线用于预热。

训练采用 HR 的近似场景逻辑，评估沿用官方 ScenarioRunner。背景行人数量为目标值，实际数量受附近可用人行道及生成位置限制。
