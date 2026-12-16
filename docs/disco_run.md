# Bench2Drive 闭环训练与评测

当前远程工作目录为 `/root/dreamerv3-carla`。建议按下面的步骤先预检，再选择短测或正式训练。算法细节见[规划与学习目标](disco_planner.md)，已跑的范围和结果见[双城验证记录](disco_validation.md)。

## 1. 准备与预检

```bash
cd /root/dreamerv3-carla
source /root/miniconda3/etc/profile.d/conda.sh
conda activate plan
export CARLA_ROOT=/root/autodl-tmp/CARLA_0.9.15
DRY_RUN=1 EPOCHS=3 bash bench2drive/run_b2d_multi_env_disco.sh 3 0 main
```

`DRY_RUN=1` 在 `bench2drive/runs/disco_rl/main/preflight/` 写出三轮 XML 和分配表，检查权重路径、CARLA 客户端版本、主表和地图文件哈希、路线覆盖及训练用可行驶区栅格。预检期间不会启动模型或仿真器。三轮默认分别使用种子 42、43、44。

评测器通过仓库根目录的 `start_carla.sh` 自动拉起和回收 CARLA。以 root 运行入口时，只有仿真器降权到 `carla_runner`。本机已准备该账户。它需要能穿过上级目录、读取脚本和地图、执行 CARLA，并在自己的主目录写运行缓存。启动脚本不递归修改目录权限。无需另外常驻一个 CARLA 服务。

## 2. 双图短测

```bash
bash bench2drive/run_b2d_disco_smoke.sh 0
```

参数为 GPU 号、可选实验名和可选初始权重。省略实验名时使用时间戳。脚本固定两个 Worker、一轮、零预热。训练使用 Town12 路线 15612、Town13 路线 3740。评测在两条独立开发路线 5423、3483 上依次执行。两条评测的结果写入当前实验目录，不会更新 `best.ckpt`。短测改变了预热长度，仅适合检查闭环和更新流程。

首次从基础权重启动的短测完成后，可以通过原始日志核对物理帧与转移计数、两个优化器的步数、模型参数变化、学习器状态恢复和评测选轨。将下面的 `plan_smoke_6` 换成自己的实验名。

```bash
HERE="$PWD/bench2drive"
source "$HERE/disco_env.sh"
python bench2drive/verify_disco_smoke.py bench2drive/runs/disco_rl/plan_smoke_6
```

## 3. 从训练到独立测试

在当前远程主机使用以下入口。脚本先用训练集微调，每轮用 dev20 选模，最后只将通过校验的 `best.ckpt` 送入独立测试。首次运行请选择新实验名。

```bash
cd /root/dreamerv3-carla
export DISCO_PIN_BASE=54 DISCO_CORES=8 DISCO_CPU_STEP=10
export DEV_WORKERS=3 TEST_WORKERS=4
EPOCHS=3 bash bench2drive/run_b2d_disco_all.sh 5 0 my_disco
```

本机 CPU 编号适用于这台远程主机。在其它平台先检查 `taskset -pc $$` 和显存，或取消 `DISCO_PIN_BASE` 由系统分配。训练默认 4 个进程，本次正式运行显式使用 5 个。每个 CARLA 都拥有独立端口、独立 CPU 区间和独立 JSON。训练时只在重规划帧渲染四张 RGB，物理、PID、奖励上下文仍为 20 Hz。开发集和 220 测试一律保持完整采集频率。

若需分开执行，可按以下顺序运行。两套命令使用相同实验名时，只需选其中一套。

```bash
EPOCHS=3 bash bench2drive/run_b2d_disco_full.sh 5 0 my_disco
R=bench2drive/runs/disco_rl
python bench2drive/audit_disco_checkpoint.py "$R/my_disco/best.ckpt" --compare-policy
bash bench2drive/run_b2d_disco_220.sh "$R/my_disco/best.ckpt" 4 0 my_disco
```

单独复测原始权重在开发集上的表现可使用以下命令。评测入口不会写训练目录的 `best.ckpt`。

```bash
BASE=bench2drive/b2d_agent/weights/w4s_b2d_route_tp_ep14.ckpt
EVAL_SUITE=dev20 bash bench2drive/run_b2d_disco_220.sh "$BASE" 3 0 original_epoch14
```

`disco_full.json` 基于 `disco_config.json` 覆盖训练超参数。每片段 1 次 Path A，第 201 次更新开始同步做 Path B。每个进程保留 4 个片段，额外回放最多相差 24 个策略版本。每 50 次更新和轮末保存训练状态。`DISCO_PROFILE` 可以指定其它覆盖文件。更换目标函数、初始模型或学习率应使用独立实验名。优化器恢复时沿用保存的学习率。

`run_b2d_disco_full.sh` 默认起始端口为 2810 和 8810，`run_b2d_disco_220.sh` 为 2910 和 8910。两者均支持 `BASE_PORT` 和 `BASE_TM_PORT`。每轮结束后 `epoch_XXX/model.ckpt` 存放该轮快照，`dev0.json` 等是并行结果，`dev.json` 按原始 XML 顺序合并并重新计算总分。每条路线等权。独立测试的 `test220/` 保存输入哈希、逐分片日志、`test220.json`、`merged.json`、`summary.json` 与逐路线的 `routes.csv`。

恢复正式训练时，保持原训练分片数量、随机种子和开发集进程数。评测单独恢复时沿用原评测模型及进程数。发生仿真崩溃时默认在该位置最多重试 3 次，可用 `DISCO_RETRIES` 调整。卡死检测默认等待 420 秒日志无更新。驾驶失败、碰撞和帧数上限均保留。若学习器在保存之间异常退出，检查点以最近写盘的模型为准，进程内未提交的回放和正在运行的回合无法逐帧恢复。

```bash
TRAIN_RESUME=1 RESUME=1 EPOCHS=3 bash bench2drive/run_b2d_disco_full.sh 5 0 my_disco
RESUME=1 bash bench2drive/run_b2d_disco_220.sh "$R/my_disco/best.ckpt" 4 0 my_disco
```

## 4. 基础多环境入口

```bash
EPOCHS=3 bash bench2drive/run_b2d_multi_env_disco.sh 3 0 main
```

按位置依次指定 Worker 数量、GPU 号、实验名、可选初始检查点。省略时分别采用 `NUM_ENVS` 或 3、`GPU` 或 0、`EXP_TAG` 或 `multi_env`、`CKPT_PATH` 或配置中的基础权重。多个 Worker 共享一张卡，建议先根据显存检查并发数。已存在训练输出时，请用新实验名或明确恢复。

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `EPOCHS` | 3 | 目标总轮数，每轮遍历全部 174 条路线一次 |
| `SHUFFLE_SEED` | 42 | 各轮在起始值上依次加 1，先按技能族均衡分配，再打散 |
| `WARMUP_STEPS` | 200 | 以 Path A 更新次数计。默认每个片段更新两次，首次 Path B 在第 202 次更新 |
| `EVAL_EVERY_EPOCHS` | 1 | 每隔指定轮数评测完整 dev20。正数时默认末轮也评测，设 0 关闭 |
| `BASE_PORT`、`BASE_TM_PORT` | 2000、8000 | 每个 Worker 递增 10，启动并行实验时使用不重叠的范围 |
| `SAVE_CKPT` | 按实验名生成 | 最新检查点，每 10 次更新和轮末写入 |
| `TRAIN_RESUME` | 0 | 恢复学习器状态，从上个完整轮次之后继续 |
| `RESUME` | 0 | 与 `TRAIN_RESUME=1` 同用，按相同 Worker 数和种子复用当前轮完成的路线 |

更多参数见 [disco_config.json](../bench2drive/b2d_agent/disco_config.json)。`route_align_weight`、`inertial_weight`、`explore_topk` 和 `env_temp_schedule` 分别控制路线先验、惯性先验、采样动作数和各 Worker 的温度。多环境默认温度按 0.45、0.35、0.60、0.50 循环。单环境使用 `explore_temp`。

中断后，如需在同一实验中继续到第 3 轮，可运行

```bash
TRAIN_RESUME=1 RESUME=1 EPOCHS=3 bash bench2drive/run_b2d_multi_env_disco.sh 3 0 main
```

恢复会读取模型、优化器、目标网络、慢速状态和轮次记录。训练集哈希不匹配或检查点落后于已完成轮次时，入口会报错。仿真现场、回放池、异步先后顺序和上次写盘后的更新无法逐步重现。仅用 `TRAIN_RESUME=1` 时，未完成的整轮会重跑。在刚开始且尚无检查点时，用新实验名重新启动。如从某个权重开始独立对照，使用新实验名并把权重路径放在第 4 个位置。

## 5. 日志和筛选

令 `R=bench2drive/runs/disco_rl`，以下路径以实验 `main` 为例。

| 文件 | 内容 |
| --- | --- |
| `$R/w4s_disco_main.ckpt` | 最新完整检查点，文件名前缀固定为 `w4s_disco_` |
| `$R/main/config.json`、`active_manifest.json` | 实际配置和当前轮分片 |
| `$R/main/central.log`、`metrics.jsonl` | 中央服务日志、逐更新和每轮汇总 |
| `$R/main/epoch_001/` | 当轮 `manifest.json`、各 Worker 的 XML、JSON 和日志，以及 `dev.json`、各开发进程日志 |
| `$R/main/completed.json` | 上一个完整轮次和训练步数 |
| `$R/main/best.ckpt`、`best.json` | 完整 dev20 平均 Driving Score 严格提升时保存的模型和审计信息 |

`metrics.jsonl` 的 `update` 行包含损失、`rho_mean`、`rho_zero_fraction`、`policy_lag_mean`、`delta_rl_abs_mean` 等。`tube_violation_rate` 只在执行 Path B 时记录。统计新转移数量时只汇总 `fresh`，该字段在同一片段的第一次更新时写入。`waived_wait_steps` 统计原本会被扣静止分、因确认停车而获得豁免的步数。`stop_windows` 是进展监督的屏蔽窗口数，两者口径不同。

每次更新另按触发本次更新的片段和其余回放片段，分别记录 `fresh_rho_zero_fraction`、`replay_rho_zero_fraction` 及对应的 `*_policy_lag_mean`。汇总这些比例时用 `fresh_count`、`replay_count` 加权。只有一列数据时省略回放列的指标。这里的计数包含同一批次的重复更新，统计唯一转移请使用上文的 `fresh.transitions`。

`train`、`dev` 按路线等权汇总，含分族 `by_family` 和违章次数。`completion_rate` 统计 Completed 和 Perfect。`success_rate` 按 Bench2Drive 汇总脚本定义，要求完赛且除最低速度外无违章。`perfect_rate` 只计 Perfect。所有最低速度事件仍完整计入违章统计。选优只用完整 dev20 的 Driving Score。驾驶失败计入得分，缺失结果、场景初始化失败或评测器异常会阻止选优。

## 6. 单独评测

```bash
R=bench2drive/runs/disco_rl
bash bench2drive/run_b2d_disco_rl.sh eval_dev - 5423,3483 0 "$R/main/best.ckpt" main_two
bash bench2drive/run_b2d_disco_rl.sh eval_dev - - 0 "$R/main/best.ckpt" main_dev20
```

这两条命令分别评测双图样本和完整开发集，需先有正式检查点。可把 `best.ckpt` 换成最新检查点。单独评测输出在 `$R/eval_dev_<实验名>_results.json`，不会参与训练过程的自动选优。`eval_orig`、`eval_disco` 的默认路线为官方 220 条，仅在确需正式测试时手动运行。单环境训练仍可用 `bash bench2drive/run_b2d_disco_rl.sh train - 15612,3740 0 - single_trial`。

## 7. 资产修复与回归测试

当前远程机已生成路线和栅格。切换安装或缺失文件时，以下命令直接读取 CARLA 的 OpenDRIVE 文件，不逐个启动地图。路线重建会改写共享主表，请在没有训练任务读表时执行。

```bash
HERE="$PWD/bench2drive"
source "$HERE/disco_env.sh"
python bench2drive/tools/build_rl_train_routes.py --num-envs 3
B2D_DATA="$HERE/data" python bench2drive/dump_drivable.py --opendrive --routes leaderboard/data/bench2drive_rl_train.xml
```

如需覆盖既有栅格，给最后一条命令追加 `--force`。未提供有效的 `bench2drive/data/drivable/<Town>.npz` 时训练会在启动前报错。若只有并发数不同，入口会从已验证的主表重新分配，无需重跑建图。基础模型、词表、Disco103 权重和栅格保留在远程工作区。

以下回归测试复用 `plan` 环境和模型权重，无需启动 CARLA。

```bash
HERE="$PWD/bench2drive"
source "$HERE/disco_env.sh"
python bench2drive/test_disco_regressions.py -v
python -m unittest discover -s disco_rl/tests -v
python bench2drive/test_w4s_disco_pipeline.py
```
