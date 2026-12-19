# HR 的 Bench2Drive 220 路线评估

在远端 `hr` 环境运行。入口继承 `train_dreamer_remote`，复用 HR 的 CARLA 启停、俯视图、状态拼接和动作转换。官方 Leaderboard 与 ScenarioRunner 负责道路、天气、车流、事件、终止条件和计分。训练进程及其 replay 不参与评估。

```bash
cd /root/HR
conda activate hr
python -u eval_bench2drive.py servers=4
```

- `configs/eval_bench2drive.yaml` 默认从 `/root/autodl-tmp/HR-b2d-segment-v2` 读取 `config.json` 和最新的完整数字权重文件。可用 `eval_checkpoint=990000` 指定权重。训练仍在写检查点时，建议显式指定步数，续跑时保持一致。
- `configs/train_envs/b2d_220.yaml` 指向官方 `leaderboard/data/bench2drive_0.0.4_val.xml`。默认全量。用 `'route_ids=[24721,25134]'` 选择 XML 原始 ID。单独验证可加 `eval_suffix=_check`，避免与正式输出混合。
- `check_only=true` 核对 XML、场景类、所选地图和权重，不启动 CARLA。默认 4 实例从 34300 起每隔 5 个端口分配一个 RPC，交通管理端口为 RPC 加 6000。更改 `servers` 或 `port` 可调整并行度或起始端口。建议等训练释放资源后再运行 4 实例。
- 官方仿真 20 Hz，HR 每两帧推理一次。每条路线重置 RSSM 和 BEV 历史，使用确定性动作，不开启训练探索。HR 读取地图及仿真器车辆、行人、信号灯真值，属于本地特权输入评估，不能作为纯传感器赛道成绩。

## 结果和续跑

输出在 `<test_logdir>/closed_loop/bench2drive/<步数><eval_suffix>/`。主进程锁定权重及 XML 的 SHA-256、配置和结果目录，按待运行路线交错分配。子进程互相独立。模拟器异常时仅重启对应端口并重试，正常驾驶失败也保留。中断后按相同步数、后缀和设置重新执行，可调整服务器数。

- `manifest.json` 记录权重和配置。`worker_<port>.log` 记录各台评估进程日志。
- `routes/<id>.json` 和 `metrics/<save_name>/metric_info.json` 分别保存路线分数和 10 Hz 运动学记录。未写完的 `.pending` 不计为完成。
- `summary.json` 的 ds、rc 使用 0 到 100 的分数，sr 为 0 到 1 的比例。部分结果按实际记录数统计。汇总包含分地图指标。`skipped` 表示场景过滤或创建失败，`not_reached` 表示路线终止时场景尚未加载。检查这两个列表，尤其关注 Town15 的停车场景。保持官方原始分数，存在跳过时应同时报告，不能声称所有场景都已执行。
- 仅当 220 个 ID 齐全时运行官方工具，生成 `merged.json`、`merged_ability.json`，并在汇总中加入 efficiency 和 smoothness。只有场景创建并执行过的情况才能解释为对应场景的能力。

## 远端依赖

Bench2Drive 0.0.4 安装在 `/root/autodl-tmp/Bench2Drive-0.0.4`，上游提交 `55831bf43c8097404157753afb21990a192c7a6d`。为兼容 Python 3.10，将官方 `leaderboard/leaderboard/utils/route_parser.py` 中的 `for elem in scenario.getchildren()` 改为 `for elem in scenario`。CARLA 0.9.15 使用 HR 的非 root 启动目录，导航 Python API 来自同版本的原始安装。评估使用独立的渲染线程配置。

Town10HD 与 Town11 的 5 像素/米地图已从对应 OpenDRIVE 重建。Town11 用分块 HDF5 保存 HR 所读取的 road、lane_marking_all 和 lane_marking_white_broken 三层，地图没有白色虚线时对应图层为空。原 Town10HD 备份及 Town11 制图脚本在 `/root/hr_work/b2d_eval/`。
