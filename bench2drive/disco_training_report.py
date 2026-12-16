#!/usr/bin/env python3
"""Summarize completed training epochs, without opening the test results."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean

from disco_metrics import read_records, summarize
from disco_runner import REPO, _sha256_file, validate_shards, write_json


def paired_dev(reference, candidate):
    a = {r["route_id"]: r["scores"]["score_composed"] for r in reference}
    b = {r["route_id"]: r["scores"]["score_composed"] for r in candidate}
    if a.keys() != b.keys() or len(a) != 20:
        raise ValueError("Paired comparison requires the same 20 validation routes")
    diff = {k: round(b[k] - a[k], 6) for k in a}
    lo = [(sum(diff.values()) - v) / 19. for v in diff.values()]
    return dict(delta=fmean(diff.values()), better=sum(v > 0 for v in diff.values()),
                worse=sum(v < 0 for v in diff.values()), ties=sum(v == 0 for v in diff.values()),
                leave_one_out_range=[min(lo), max(lo)], differences=diff)


def replay_usage(rows):
    """Distinguish repeated optimisation from distinct experience."""
    first = Counter()
    replay = Counter()
    for row in rows:
        ids = row.get("batch_envs", ())
        first.update(ids[:1])
        replay.update(ids[1:])
    result = dict(fresh_by_env=dict(first), replay_by_env=dict(replay),
                  fresh_steps=sum(r.get("fresh_count", 0) for r in rows),
                  replay_steps=sum(r.get("replay_count", 0) for r in rows))
    draws = [r for r in rows if "replay_draw" in r]
    if not draws:
        return result
    stats = [r["replay_draw"] for r in draws]
    def ratio(num, den):
        return sum(d.get(num, 0) for d in stats) / max(1, sum(d[den] for d in stats))
    result.update(eligible_critical_fraction=ratio("eligible_critical", "eligible"),
                  sampled_critical_fraction=ratio("sampled_critical", "draws"),
                  mean_weight_mass=fmean(d.get("weight_mass", 1.) for d in stats))
    fresh, used, metrics, ess = {}, Counter(), {}, []
    for row in draws:
        names = row.get("window_ids")
        if not names:
            continue
        lengths = row["window_uses"]
        coeffs = row["window_coefficients"]
        if len(set(names)) != len(names) or len(names) != len(lengths) or len(names) != len(coeffs):
            raise ValueError(f"Invalid replay draw at step {row['step']}")
        if not row.get("repeat", 0):
            if names[0] in fresh:
                raise ValueError("Fresh segment triggered two updates")
            fresh[names[0]] = row["window_priority"][0]
        used.update(names[1:])
        mass = sum(l * c for l, c in zip(lengths, coeffs))
        ess.append(mass**2 / (sum(l * c**2 for l, c in zip(lengths, coeffs)) * sum(lengths)))
    if fresh:
        for key, priority in (("event", 5.), ("close", 3.), ("moving_or_wait", 1.), ("idle", .25)):
            counts = [used[k] for k, v in fresh.items() if v == priority]
            if counts:
                metrics[key] = dict(windows=len(counts), replayed_once_or_more=sum(bool(n) for n in counts),
                                    mean_replays=fmean(counts), max_replays=max(counts))
        result.update(by_priority=metrics, distinct_replayed=len(used),
                      replayed_from_previous_epoch=len(used.keys() - fresh.keys()),
                      mean_effective_fraction=fmean(ess))
    return result


def dense_summary(rows):
    keys = ("eligible_states", "alternative_states", "critical_pairs", "event_pairs", "close_success_pairs",
            "selector_unsafe", "reference_selector_unsafe", "selector_fixed", "selector_regressed",
            "generator_valid_states", "generator_repair_points", "generator_safe_slots", "reference_safe_slots",
            "generator_no_safe", "reference_no_safe", "archive_samples", "archive_pairs",
            "target_critical", "target_ordinary", "target_critical_changes", "target_ordinary_changes")
    active = [r for r in rows if r.get("dense")]
    if not active:
        return {}
    def count(items):
        return {k: int(sum(r.get(k, 0) for r in items)) for k in keys}
    summary = count(active)
    summary.update(bank_max=int(max(r.get("bank_size", 0) for r in active)),
                   updates=len(active), by_skill={})
    # Selector outcomes compare two scorers on the same proposals. Generator
    # safety counts use the same logged futures. Neither is a closed-loop win.
    for skill in sorted({r.get("skill") for r in active if r.get("skill")}):
        summary["by_skill"][skill] = count([r for r in active if r.get("skill") == skill])
    return summary


def interrupted_transitions(folder, updates):
    """Report previously optimized fragments separately. Never rewrite history."""
    evidence = folder / "interruptions.json"
    boundaries = []
    if evidence.exists():
        boundaries = json.loads(evidence.read_text())["after_steps"]
        if not set(boundaries) <= {r["step"] for r in updates}:
            raise ValueError("Unverified interruption step")
    # Pre-episode-ID runs are separated only at documented process restarts.
    attempts = defaultdict(list)
    generation = 0
    for row in updates:
        if "fresh" in row:
            key = (row["route_id"], row.get("episode_id") or f"session_{generation}")
            attempts[key].append(row)
        if row["step"] in boundaries:
            generation += 1
    interrupted = defaultdict(list)
    for (route, episode), group in attempts.items():
        if any(r["fresh"]["terminal_transitions"] for r in group):
            continue
        others = [g for (r, _), g in attempts.items() if r == route
                  and g[0]["step"] > group[-1]["step"] and g[-1]["fresh"]["terminal_transitions"]]
        if others:
            interrupted[route + "_rep0"].append(dict(
                episode=episode, env=group[0]["env_id"], first_step=group[0]["step"], last_step=group[-1]["step"],
                transitions=sum(r["fresh"]["transitions"] for r in group)))
    return dict(interrupted)


def update_stats(rows):
    if not rows:
        raise ValueError("No updates for this epoch")
    b = [r for r in rows if "loss_path_b" in r]
    values = {}
    for key in ("loss_path_a", "loss_path_b", "loss_disco", "loss_out", "loss_fut", "loss_q_cf",
                "rho_mean", "rho_zero_fraction", "policy_lag_mean", "delta_rl_abs_mean", "delta_rl_span",
                "delta_rl_flip_rate", "reference_kl", "reference_scorer", "reference_flip_rate",
                "generator_xy_shift", "tube_violation_rate", "gnorm_a", "gnorm_b", "elapsed_s",
                "meta_entropy", "target_entropy", "target_prior_kl", "delta_rl_raw_abs", "residual_saturation",
                "loss_selection", "loss_raw_guard", "loss_archive_selection", "loss_clearance", "loss_forward_guard",
                "archive_clearance_guard", "suppressed_elite_mass"):
        samples = [r[key] for r in rows if key in r]
        if samples:
            values[key] = fmean(samples)
    for group in ("fresh", "replay"):
        count = group + "_count"
        n = sum(r.get(count, 0) for r in rows)
        if n:
            for metric in ("rho_zero_fraction", "policy_lag_mean"):
                key = group + "_" + metric
                values[key] = sum(r.get(count, 0) * r.get(key, 0.) for r in rows) / n
    result = dict(updates_a=len(rows), updates_b=len(b), mean=values, replay=replay_usage(rows),
                  dense=dense_summary(rows),
                  clipped_a=sum(r["gnorm_a"] > 5 for r in rows),
                  clipped_b=sum(r["gnorm_b"] > 2 for r in b))
    for key in ("cuda_peak_mb", "cuda_reserved_mb", "policy_lag_max", "q_bonus_abs_max",
                "tube_violation_rate", "pending", "target_max_correction"):
        result["max_" + key] = max((r[key] for r in rows if key in r), default=None)
    return result


def audit_epoch(folder, updates, reference=None):
    info = json.loads((folder / "manifest.json").read_text())
    validate_shards(info, info["num_envs"])
    train = []
    for shard in info["env_xmls"]:
        name = "env" + str(shard["env_id"])
        train.extend(read_records(folder / (name + ".json"), shard["path"]))
    if set(r["route_id"] for r in train) != {"RouteScenario_" + k + "_rep0" for k in info["train_route_ids"]}:
        raise ValueError("Training result IDs differ from the manifest")
    counts = defaultdict(Counter)
    times = []
    for item in updates:
        if "fresh" not in item:
            continue
        row = item["fresh"]
        if row["drivable_labels"] != row["transitions"] or row["blocked_progress_labels"]:
            raise ValueError(f"Invalid supervision at step {item['step']}")
        times.append(row.get("max_actor_wait_ms", 0.))
        counts[item["route_id"] + "_rep0"].update({
            k: v for k, v in row.items() if k not in ("max_actor_wait_ms", "reward_min")
        })
    totals = Counter()
    for c in counts.values():
        totals.update(c)
    issues = {}
    for record in train:
        key = record["route_id"]
        c = counts[key]
        # CARLA reports 200.05s on the capped frame: no action on that extra tick.
        ticks = min(4000, round(record["meta"]["duration_game"] * 20))
        expected = (max(ticks - 1, 0) + 9) // 10
        if c["terminal_transitions"] != 1 or c["transitions"] != expected:
            issues[key] = dict(expected=expected, observed=c["transitions"], terminals=c["terminal_transitions"])
    interrupted = interrupted_transitions(folder, updates)
    excess = {key: sum(g["transitions"] for g in attempts) for key, attempts in interrupted.items()}
    unexplained = {k: v for k, v in issues.items()
                   if v["terminals"] != 1 or v["observed"] - excess.get(k, 0) != v["expected"]}
    summary = dict(epoch=info["epoch"], train=summarize(train), fresh=dict(totals),
                   interrupted=interrupted, interrupted_transitions=sum(excess.values()),
                   unexplained_mismatches=unexplained,
                   max_actor_wait_ms=max(times, default=None), transition_mismatches=issues,
                   **update_stats(updates))
    if (folder / "dev.json").is_file():
        dev_path = REPO / info["dev_xml"]
        if _sha256_file(dev_path) != info["dev_sha256"]:
            raise ValueError("Developer split was modified")
        dev = read_records(folder / "dev.json", dev_path)
        summary["dev"] = summarize(dev)
        if reference:
            summary["paired_dev"] = paired_dev(read_records(reference, dev_path), dev)
    ck = folder / "model.ckpt"
    if ck.exists():
        summary["checkpoint_sha256"] = _sha256_file(ck)
    return summary


def audit(root, reference=None):
    cfg = json.loads((root / "config.json").read_text())
    epochs = {}
    updates = {}
    for line in (root / "metrics.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["kind"] == "update":
            step = int(row["step"])
            if step in updates:
                raise ValueError(f"Repeated step {step}. Check for a rolled-back checkpoint before analysis.")
            updates[step] = row
        if row["kind"] == "train":
            epochs[int(row["epoch"])] = int(row["step"])
    summaries, start = [], 0
    for epoch, end in sorted(epochs.items()):
        if epoch != len(summaries) + 1 or end <= start:
            raise ValueError("Inconsistent training epochs")
        batch = [updates[i] for i in range(start + 1, end + 1)]
        summary = audit_epoch(root / f"epoch_{epoch:03d}", batch, reference)
        summary["last_step"] = end
        summaries.append(summary)
        start = end
    if not summaries:
        raise ValueError("No completed training epoch yet")
    first_info = json.loads((root / "epoch_001/manifest.json").read_text())
    result = dict(run=root.name, base_sha256=_sha256_file(Path(cfg["ckpt"])),
                  train_sha256=cfg.get("expected_train_sha256", first_info["train_sha256"]), epochs=summaries,
                  overall=update_stats([updates[i] for i in range(1, start + 1)]))
    best = root / "best.json"
    if best.exists():
        meta = json.loads(best.read_text())
        evaluated = [s for s in summaries if "dev" in s]
        winner = max(evaluated, key=lambda s: s["dev"]["driving_score"])
        if (meta["epoch"] != winner["epoch"] or meta["step"] != winner["last_step"]
                or meta["driving_score"] != winner["dev"]["driving_score"]
                or meta["checkpoint_sha256"] != _sha256_file(root / "best.ckpt")
                or meta["checkpoint_sha256"] != winner.get("checkpoint_sha256", meta["checkpoint_sha256"])):
            raise ValueError("Best model differs from the strictly best verified dev20 epoch")
        result["best_epoch"] = winner["epoch"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Training run directory")
    parser.add_argument("--reference", type=Path, help="Optional complete epoch-14 dev20 JSON")
    args = parser.parse_args()
    report = audit(args.root, args.reference)
    target = args.root / "training_report.json"
    write_json(target, report)
    for row in report["epochs"]:
        print("epoch", row["epoch"], "A/B", row["updates_a"], row["updates_b"],
              "routes", row["train"]["routes"], "transitions", row["fresh"]["transitions"],
              "count mismatches", len(row["transition_mismatches"]),
              "dev DS", row.get("dev", {}).get("driving_score", "pending"))
    print(target)
