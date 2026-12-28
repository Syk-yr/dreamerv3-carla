"""Read the fixed DiscoRL study. No model or simulator is launched."""
import argparse
import csv
import json
from pathlib import Path

DEFAULT = Path("/root/autodl-tmp/HR-discorl/interaction_1221")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(root):
    with (root / "analysis/effects.csv").open(encoding="utf-8", newline="") as f:
        effects = list(csv.DictReader(f))
    mechanism = root / "probe/analysis"
    result = read(mechanism / "mechanism.json")
    experiment = read(mechanism / "actor_experiment.json")
    training = read(mechanism / "regime.json")["training"]
    expected = read(root / "models.json")["models"][f"s{result['seed']}_meta"]
    if result["source"] != expected["sha256"]:
        raise ValueError("The mechanism study used a different checkpoint")
    print("Town13 闭环  ·  在线 DiscoRL 与对照的成功率差，单位为百分点")
    for label, cohort, panel, ref in [
        ("预设主评测", "main", "all", "base"),
        ("已测扩展组", "reserve", "all", "base"),
        ("合计", "expanded", "all", "base"),
        ("多交互", "expanded", "multi", "base"),
        ("双冲突", "expanded", "two_conflicts", "base"),
        ("合计与固定规则比较", "expanded", "all", "frozen"),
    ]:
        row, = [r for r in effects if r["cohort"] == cohort and r["panel"] == panel
                and r["model"] == "meta" and r["reference"] == ref
                and r["seed"] == "mean" and r["metric"] == "success_pct"]
        print(f"  {label}  n={row['n']}   {float(row['delta']):+.2f}   "
              f"95% CI [{float(row['lower']):+.2f}, {float(row['upper']):+.2f}]")
    print(f"\n梯度回放  ·  种子 {result['seed']}，{result['n_blocks']} 组支持数据，"
          f"{result['n_queries']} 条查询路线")
    print(f"  原训练的 {training['positive_meta']} 次外层更新中，"
          f"同场景家族且都出现双冲突的周期有 {training['double_family_match']} 次")
    for title, group, key in [
        ("奖励反号后的优势余弦", "support", "adv_reverse_cos"),
        ("奖励反号后的生成器梯度余弦", "support", "current_reverse_cos"),
        ("规则原样返回策略时与实际梯度的余弦", "support", "identity_gen_cos"),
        ("换回初始规则后的生成器梯度余弦", "support", "initial_gen_cos"),
        ("奖励反号后 Adam 更新方向的余弦", "adam", "gen_reverse_cos"),
        ("外层 XY 与离散选轨梯度范数比", "query", "xy_to_mode"),
    ]:
        print(f"  {title}中位数  {result[group][key]['median']:.5f}")
    c = result["critic"]
    print(f"  价值预测 RMSE  {c['rmse']:.4f}，恒为零  {c['zero_rmse']:.4f}")
    print("\n固定输入，分别按原始奖励和反向奖励更新一次")
    for name, key in [("原 KL", "original"), ("优势方向和规则权重", "signed_rule"),
                      ("优势方向和单位权重", "signed_unit"), ("原奖励下规则权重与单位权重", "rule_vs_unit")]:
        e = experiment[key]
        print(f"  {name}  选轨变化 {e['swaps']}/{e['steps']}，控制变化 {e['changed']}/{e['ticks']}")
    print("回放保留实际车辆状态和控制器历史。控制变化按任一控制分量的绝对差大于 0.05 统计。")
    print("替代目标未训练或评测闭环驾驶成绩。")
    print(root / "README.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, nargs="?", default=DEFAULT)
    summarize(parser.parse_args().study)


if __name__ == "__main__":
    main()
