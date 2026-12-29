"""GPU batched offline meta-training of Disco103 + MetaAdapter on cached real CARLA episodes.

Implements the DiscoRL (Nature 2025) population-based batched meta-gradient paradigm:
- Maintains P=4 live inner-learner agents at staggered training ages (resetting periodically)
- Splits by (town, route) with optional validation folds pinned across buffer refreshes
- Each outer step runs K_inner support updates per agent and evaluates on B_q unseen query
  episodes (P * B_q = 16 unseen query episodes per outer step!), producing a low-variance
  meta-gradient for both Disco103 and MetaAdapter in seconds on GPU.
- Exports a standalone planner-agnostic rule checkpoint (`learned_rule.pt`) usable via
  `rule_from=/path/to/learned_rule.pt`.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .buffer import cache_contract, partition_buffer, validation_folds
from .checkpoint import write_json
from .config import settings
from .core import utils
from .learner import Learner, query_objective
from .planner import build_planner
from .policy import Policy
from .rollout import Episode
from .rule import head_parameters


def load_episode(path, device):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    cache = {}
    for k, v in raw["cache"].items():
        t = v.to(device)
        if t.dtype == torch.float16:
            t = t.float()
        cache[k] = t

    def mv(x):
        return x.to(device) if isinstance(x, torch.Tensor) else None

    ep = Episode(
        cache=cache,
        actions=mv(raw["actions"]),
        sampled=mv(raw["sampled"]),
        behavior=mv(raw["behavior"]),
        means=mv(raw["means"]),
        rewards=mv(raw["rewards"]),
        terminal=mv(raw["terminal"]),
        discounts=mv(raw["discounts"]),
        stats=raw["stats"],
        used_knots=mv(raw.get("used_knots")),
        safe_speed=mv(raw.get("safe_speed")),
        occupancy=mv(raw.get("occupancy")),
        cf_scores=mv(raw.get("cf_scores")),
    )
    return ep


def split_buffer(files, seed=1002, query_frac=0.35):
    """Route-disjoint, family-stratified split into support and query pools."""
    by_route = defaultdict(list)
    for f in sorted(files):
        raw = torch.load(f, map_location="cpu", weights_only=False)
        st = raw["stats"]
        if st.get("decisions", 0) < 4:
            continue
        key = (st["town"], int(st["route"]))
        by_route[key].append((f, st.get("family", "other")))

    by_family = defaultdict(list)
    for key, items in sorted(by_route.items()):
        fam = items[0][1]
        by_family[fam].append((key, [f for f, _ in items]))

    rng = random.Random(seed)
    support, query = [], []
    for fam in sorted(by_family):
        routes = list(by_family[fam])
        rng.shuffle(routes)
        n_q = max(1, round(len(routes) * query_frac)) if len(routes) >= 2 else 0
        for _, fs in routes[:n_q]:
            query.extend(fs)
        for _, fs in routes[n_q:]:
            support.extend(fs)
    return support, query


class InnerAgent:
    """One live inner-loop learner inside the DiscoRL agent population."""
    def __init__(self, base_params, learner):
        self.params = {k: v.detach().clone().requires_grad_(True) for k, v in base_params.items()}
        self.rule_state = learner.rule.init_meta_state(0, head_parameters(self.params))
        self.rule_state["target_params"] = {k: x.clone() for k, x in head_parameters(self.params).items()}
        self.adam = learner.inner.init(self.params)
        self.age = 0


def sample_matched_pair(pool, by_family, rng, k_sup=2, k_qry=4, q_pool=None, q_by_family=None):
    """Sample k_sup support episodes and k_qry route-disjoint query episodes."""
    fams = [f for f, xs in q_by_family.items() if xs and by_family.get(f)]
    if fams and rng.random() < 0.7:
        fam = rng.choice(fams)
        sup_cands = by_family[fam]
        qry_cands = q_by_family[fam]
        sups = [rng.choice(sup_cands) for _ in range(k_sup)]
        # Mix same-family + general unseen queries for generalization
        qrys = [rng.choice(qry_cands) for _ in range(min(2, k_qry))]
        while len(qrys) < k_qry:
            qrys.append(rng.choice(q_pool))
    else:
        sups = [rng.choice(pool) for _ in range(k_sup)]
        qrys = [rng.choice(q_pool) for _ in range(k_qry)]
    return sups, qrys


def trust_penalty(parameters, original, weight):
    if len(parameters) != len(original) or not parameters:
        raise ValueError("Parameter anchor does not match the original rule")
    return weight * sum((p - p0).square().sum() for p, p0 in zip(parameters, original))


def validate_rule(learner, base_params, folds, to_device, cf_weight):
    """Run fresh two-update inner learners, without touching live agents or optimizer state."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    old_step, old_meta, old_mode = learner.step, learner.meta, learner.cfg.mode
    losses, utilities = [], []
    try:
        learner.step, learner.meta, learner.cfg.mode = 0, False, "frozen"
        for support, query_groups in folds:
            agent = InnerAgent(base_params, learner)
            params, state, adam = agent.params, agent.rule_state, agent.adam
            for episode in support:
                params, state, adam, _ = learner.inner_update(
                    params, state, adam, to_device(episode), offline=True)
                state = utils.detach(state)
            with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                for episodes in query_groups:
                    # Repeated routes after refresh still count only once.
                    q_loss, utility = [], []
                    for episode in episodes:
                        query = to_device(episode)
                        plans, outputs = learner.policy.run(params, query.cache)
                        obj, _ = query_objective(learner.policy, query, plans, outputs,
                                                 outer_cf_weight=cf_weight, offline=True)
                        probs = outputs["logits"][:-1].softmax(-1)
                        q_loss.append(obj.item())
                        utility.append((probs * query.cf_scores).sum(-1).mean().item())
                    losses.append(float(np.mean(q_loss)))
                    utilities.append(float(np.mean(utility)))
    finally:
        learner.step, learner.meta, learner.cfg.mode = old_step, old_meta, old_mode
    loss, util = float(np.mean(losses)), float(np.mean(utilities))
    if not (np.isfinite(loss) and np.isfinite(util)):
        raise FloatingPointError("Non-finite validation statistics")
    return dict(val_routes=len(losses), val_cf_util=util, val_query_loss=loss, score=util - .15 * loss)


def save_rule(path, learner, args, step, summary):
    # Only deployment data here. No cached observations, labels or training optimizer state.
    payload = dict(
        format="hr-discorl-rule-v5" if args.val_frac else "hr-discorl-rule-v4",
        outer_steps=step, population=args.population, k_inner=args.k_inner, k_query=args.k_query,
        meta_model=learner.rule.meta_net.state_dict(),
        meta_adapter=learner.rule.adapter.state_dict(), summary=summary,
    )
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_best(out_path, learner, args, step, summary):
    import shutil
    best = out_path.with_suffix("") / "best_rule.pt"
    save_rule(best, learner, args, step, summary)
    tmp = out_path.with_suffix(".pt.tmp")
    shutil.copyfile(best, tmp)
    os.replace(tmp, out_path)


def main():
    p = argparse.ArgumentParser(description="Batched GPU offline meta-training of Disco103 + MetaAdapter.")
    p.add_argument("--buffer", action="append", required=True,
                   help="Directory of collected .pt episodes. Repeat to merge refresh rounds")
    p.add_argument("--planner", default="world4scorer")
    p.add_argument("--discorl-cfg", default="v4")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--val-frac", type=float, default=0., help="Held-out fraction by distinct routes")
    p.add_argument("--split-from", help="Previous split.json to pin earlier routes across rounds")
    p.add_argument("--meta-trust-l2", type=float, default=0.)
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=5, help="Stop after N stale checks, 0 disables")
    p.add_argument("--out", required=True, help="Output path for learned_rule.pt")
    p.add_argument("--outer-steps", type=int, default=200)
    p.add_argument("--population", type=int, default=4, help="Parallel live agents per outer step")
    p.add_argument("--k-inner", type=int, default=2, help="Support updates per agent per outer step")
    p.add_argument("--k-query", type=int, default=4, help="Unseen query episodes per agent per outer step")
    p.add_argument("--max-age", type=int, default=12, help="Reset inner agent after this many outer steps")
    p.add_argument("--seed", type=int, default=1002)
    p.add_argument("--outer-cf-weight", type=float, default=0.25)
    p.add_argument("--meta-lr", type=float, default=1e-4)
    p.add_argument("--adapter-lr", type=float, default=2e-3)
    args = p.parse_args()

    if min(args.outer_steps, args.population, args.k_inner, args.k_query, args.max_age, args.val_every) < 1:
        p.error("Step, batch size, age and interval must be positive")
    if not 0 <= args.val_frac < .75 or args.patience < 0:
        p.error("Expected 0 <= val-frac < .75 and non-negative patience")
    if not np.isfinite(args.meta_trust_l2) or args.meta_trust_l2 < 0:
        p.error("L2 weight must be finite and non-negative")
    if args.split_from and not args.val_frac:
        p.error("Inheriting a held-out split requires --val-frac")
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    folders = [Path(d).expanduser().resolve(strict=True) for d in args.buffer]
    if len(set(folders)) != len(folders):
        p.error("Each buffer may only be used once")
    files = [path for d in folders for path in sorted(d.glob("ep_*.pt"))]
    if len(files) < 10 or any(not any(d.glob("ep_*.pt")) for d in folders):
        raise RuntimeError(f"Expected non-empty buffers with >=10 episodes in total, found {len(files)}")
    work = out_path.with_suffix("")
    if args.val_frac and (work.exists() or out_path.exists() or out_path.suffix != ".pt"):
        p.error("Use an unused .pt output name for a new held-out run")

    _, cfg = settings([
        "train", f"planner={args.planner}", f"discorl={args.discorl_cfg}",
        "mode=meta", f"seed={args.seed}",
        f"outer_cf_weight={args.outer_cf_weight}",
        f"meta_lr={args.meta_lr}",
        f"adapter_meta_lr={args.adapter_lr}",
        f"steps={max(20 if args.planner == 'dinodrift' else 18, args.max_age)}",
        *args.override,
    ])
    if cfg.mode != "meta" or cfg.rule_from is not None:
        p.error("Offline training always starts from the original Disco103 rule")
    val_files = []
    if args.val_frac:
        parts, manifest = partition_buffer(files, cache_contract(cfg), args.seed, args.val_frac,
                                           args.split_from, strict=cfg.planner == "dinodrift")
        sup_files, qry_files, val_files = parts["support"], parts["query"], parts["val"]
        work.mkdir()
        write_json(work / "split.json", manifest)
        write_json(work / "run.json", vars(args))
    else:
        if cfg.planner == "dinodrift":
            p.error("DinoDrift requires a route-disjoint --val-frac, recommend 0.20")
        sup_files, qry_files = split_buffer(files, seed=args.seed)
    print(f"Loaded buffer: total={len(files)} support={len(sup_files)} query={len(qry_files)} "
          f"val={len(val_files)} (route-disjoint)", flush=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    planner = build_planner(cfg.agent[cfg.planner], cfg.device)
    policy = Policy(planner, cfg).to(cfg.device).eval()
    learner = Learner(policy, cfg)
    if args.val_frac:
        learner.outer.param_groups[1]["weight_decay"] = .005
    rule_params = tuple(learner.rule.meta_net.parameters())
    original = tuple(p.detach().clone() for p in rule_params)
    base_params = {k: v.detach().clone() for k, v in policy.parameters_for_update().items()}

    # Pre-load episodes onto CPU (fast transfer to GPU per step, low VRAM overhead)
    print("Pre-loading episodes into RAM...", flush=True)
    sup_eps = [load_episode(f, "cpu") for f in sup_files]
    qry_eps = [load_episode(f, "cpu") for f in qry_files]
    val_eps = [load_episode(f, "cpu") for f in val_files]
    for ep in sup_eps + qry_eps + val_eps:
        ep.validate()
    folds = list(validation_folds(val_eps, args.seed + 131)) if val_eps else []
    sup_by_fam = defaultdict(list)
    qry_by_fam = defaultdict(list)
    for ep in sup_eps:
        sup_by_fam[ep.stats.get("family", "other")].append(ep)
    for ep in qry_eps:
        qry_by_fam[ep.stats.get("family", "other")].append(ep)

    def to_device(ep):
        return Episode(
            cache={k: v.to(cfg.device, non_blocking=True) for k, v in ep.cache.items()},
            actions=ep.actions.to(cfg.device, non_blocking=True),
            sampled=ep.sampled.to(cfg.device, non_blocking=True),
            behavior=ep.behavior.to(cfg.device, non_blocking=True),
            means=ep.means.to(cfg.device, non_blocking=True),
            rewards=ep.rewards.to(cfg.device, non_blocking=True),
            terminal=ep.terminal.to(cfg.device, non_blocking=True),
            discounts=ep.discounts.to(cfg.device, non_blocking=True),
            stats=ep.stats,
            used_knots=ep.used_knots.to(cfg.device, non_blocking=True) if ep.used_knots is not None else None,
            safe_speed=ep.safe_speed.to(cfg.device, non_blocking=True) if ep.safe_speed is not None else None,
            occupancy=ep.occupancy.to(cfg.device, non_blocking=True) if ep.occupancy is not None else None,
            cf_scores=ep.cf_scores.to(cfg.device, non_blocking=True) if ep.cf_scores is not None else None,
        )

    rng = random.Random(args.seed + 77)
    agents = [InnerAgent(base_params, learner) for _ in range(args.population)]
    # Stagger initial ages so population spans early, mid, and mature lifetimes
    for idx, ag in enumerate(agents):
        ag.age = (idx * args.max_age) // args.population

    meta_params = tuple(learner.rule.meta_net.parameters()) + tuple(learner.rule.adapter.parameters())
    history, val_history = [], []
    best_val, best_step, stale = -float("inf"), None, 0
    t_start = time.monotonic()

    def score(step):
        values = validate_rule(learner, base_params, folds, to_device, args.outer_cf_weight)
        row = dict(step=step, **values)
        val_history.append(row)
        write_json(work / "val_history.json", val_history)
        print("validation " + json.dumps(row), flush=True)
        return row

    if folds:
        # Report unmodified Disco103 separately from the best learned checkpoint.
        score(0)

    from torch.nn.attention import SDPBackend, sdpa_kernel

    for step in range(1, args.outer_steps + 1):
        learner.outer.zero_grad(set_to_none=True)
        total_q = args.population * args.k_query
        step_loss = 0.0
        step_cf_util = 0.0
        step_metrics = defaultdict(list)

        for ag in agents:
            # Reset aged agents back to base planner (DiscoRL population turnover)
            if ag.age >= args.max_age:
                ag.__init__(base_params, learner)
            learner.step = ag.age  # TA-LPG lifetime conditioning matches inner agent age!

            sups, qrys = sample_matched_pair(
                sup_eps, sup_by_fam, rng,
                k_sup=args.k_inner, k_qry=args.k_query,
                q_pool=qry_eps, q_by_family=qry_by_fam,
            )
            fast, state, adam = ag.params, ag.rule_state, ag.adam
            for s_ep in sups:
                fast, state, adam, m = learner.inner_update(
                    fast, state, adam, to_device(s_ep), offline=True
                )
                for k in ("gain", "cf_scale", "disco_scale", "w_anchor", "cf_kl"):
                    if k in m:
                        step_metrics[k].append(m[k])

            # Accumulate outer meta-gradient across k_query unseen query episodes
            q_loss_sum = 0.0
            with sdpa_kernel(SDPBackend.MATH):
                for q_ep in qrys:
                    q_dev = to_device(q_ep)
                    plans, out = policy.run(fast, q_dev.cache)
                    obj, _ = query_objective(
                        policy, q_dev, plans, out,
                        outer_cf_weight=args.outer_cf_weight,
                        offline=True,
                    )
                    if not torch.isfinite(obj):
                        raise FloatingPointError(f"Non-finite outer query loss at step {step}")
                    q_loss_sum = q_loss_sum + obj / total_q
                    with torch.no_grad():
                        if q_dev.cf_scores is not None:
                            probs = out["logits"][:-1].softmax(-1)
                            step_cf_util += (probs * q_dev.cf_scores).sum(-1).mean().item() / total_q

            # Backward per agent immediately to keep peak GPU memory tiny!
            q_loss_sum.backward()
            step_loss += q_loss_sum.item()

            # Advance live agent state (detached)
            ag.params = {k: v.detach().clone().requires_grad_(True) for k, v in fast.items()}
            ag.rule_state = utils.detach(state)
            ag.adam = utils.detach(adam)
            ag.age += 1

        trust = trust_penalty(rule_params, original, args.meta_trust_l2)
        if args.meta_trust_l2:
            trust.backward()
        norm = torch.nn.utils.clip_grad_norm_(meta_params, 1.0, error_if_nonfinite=True).item()
        before = [p.detach().clone() for p in meta_params]
        learner.outer.step()
        m_upd = torch.stack([(p.detach() - b).norm() for p, b in zip(meta_params, before)]).norm().item()

        row = dict(
            step=step,
            loss=step_loss,
            cf_util=step_cf_util,
            meta_grad=norm,
            meta_trust_penalty=trust.item(),
            rule_drift_l2=torch.stack([(x.detach() - y).norm() for x, y in zip(rule_params, original)]).norm().item(),
            meta_update=m_upd,
            w_rl=float(np.mean(step_metrics["gain"])),
            cf_scale=float(np.mean(step_metrics["cf_scale"])),
            disco_scale=float(np.mean(step_metrics["disco_scale"])),
            w_anchor=float(np.mean(step_metrics["w_anchor"])),
            cf_kl=float(np.mean(step_metrics["cf_kl"])),
            elapsed=time.monotonic() - t_start,
        )
        history.append(row)

        if step == 1 or step % 10 == 0 or step == args.outer_steps:
            gb = [round(x, 4) for x in learner.rule.adapter.gate_head.bias.detach().cpu().tolist()]
            dw = learner.rule.adapter.delta_head.weight.detach().norm().item()
            print(
                f"outer {step:3d}/{args.outer_steps} loss={step_loss:+.4f} cf_util={step_cf_util:+.4f} "
                f"m_grad={norm:.3f} m_upd={m_upd:.4f} w_rl={row['w_rl']:.3f} cf_sc={row['cf_scale']:.3f} "
                f"disc={row['disco_scale']:.3f} anc={row['w_anchor']:.3f} dw={dw:.3f} gb={gb} ({row['elapsed']:.0f}s)",
                flush=True,
            )

        if folds:
            if step % args.val_every == 0 or step == args.outer_steps:
                val = score(step)
                if val["score"] > best_val:
                    best_val, best_step, stale = val["score"], step, 0
                    save_best(out_path, learner, args, step, {**row, **val})
                else:
                    stale += 1
                write_json(out_path.with_suffix(".history.json"), dict(
                    args=vars(args), history=history, best_step=best_step, best_score=best_val,
                    initial_score=val_history[0]["score"], val_history=val_history))
                if args.patience and stale >= args.patience:
                    print(f"Early stop at {step}, best trained step {best_step}", flush=True)
                    break
        elif step % 25 == 0 or step == args.outer_steps:
            save_rule(out_path, learner, args, step, row)
            write_json(out_path.with_suffix(".history.json"), dict(args=vars(args), history=history))
    print(f"SAVED META-TRAINED RULE TO {out_path} in {time.monotonic()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
