"""Per-episode risk labels for the world-model collision head.

Design (all data work happens here, at episode save time)
---------------------------------------------------------
The head regresses a **distance in steps**, not a probability:

    risk_dist[t]  steps until the next collision at or after t (0 on the crash
                  frame), capped; pure, retrospective, canonical.
    hazard[t]     road-hazard distance from the time-to-collision at t:
                  p = clip(1 - min_ttc / ttc_safe, 0, 1)
                  hazard = -tau * ln(p)          (cap when p == 0)
    risk[t]       min(risk_dist, hazard)  ->  the head's target, in steps.

Why distance instead of a binary/score target
  * a crash-only label cannot see a near miss (TTC 0.5 s, avoided): with
    `hazard` folded in, those states get a small distance and a high score;
  * symlog two-hot regression retains distance information. Rare dangerous
    states still need sufficient sampling; regression does not remove imbalance.
  * the score used by control is a pure transform:
        score = exp(-risk / tau),  tau = risk_horizon / 2
    which is monotone in the distance and lands in [0, 1].

Everything the head consumes is written here, once per episode, so
`WorldModel._train` keeps the generic `pred.log_prob(data[name])` loop.
"""

import numpy as np
import zlib

RISK_DIST_CAP = 50.0
TTC_SAFE = 2.0          # s, time-to-collision at which hazard becomes non-zero
RISK_FLOOR = 1e-4       # keeps -tau*ln(p) finite

_CFG = {"horizon": 10.0, "cap": RISK_DIST_CAP, "ttc_safe": TTC_SAFE}


def configure(horizon=10.0, cap=RISK_DIST_CAP, ttc_safe=TTC_SAFE):
    """Set the mapping used when episodes are written (called by dreamer.py)."""
    if not all(np.isfinite(x) and x > 0 for x in (horizon, cap, ttc_safe)):
        raise ValueError("Risk horizon, cap and TTC threshold must be finite and positive.")
    if cap < 2 * horizon:
        raise ValueError("risk_dist_cap must be at least 2 * risk_horizon.")
    _CFG.update(
        horizon=max(1.0, float(horizon)),
        cap=float(cap),
        ttc_safe=max(0.1, float(ttc_safe)),
    )


def get_config():
    return dict(_CFG)


def _tau(horizon=None):
    return max(1.0, (_CFG["horizon"] if horizon is None else float(horizon)) / 2.0)


def time_to_collision(collision, cap=None):
    """Steps until the next collision at or after t (0 on the crash frame)."""
    cap = _CFG["cap"] if cap is None else float(cap)
    crash = np.asarray(collision).reshape(-1) > 0.5
    dist = np.full(crash.shape, cap, dtype=np.float32)
    nxt = cap
    for t in range(crash.shape[0] - 1, -1, -1):
        nxt = 0.0 if crash[t] else min(cap, nxt + 1.0)
        dist[t] = nxt
    return dist


def hazard_distance(min_ttc, horizon=None, ttc_safe=None):
    """Time-to-collision (s) -> equivalent steps-to-danger.

    p = clip(1 - ttc / ttc_safe, 0, 1) is the standard "safety margin" hazard:
    0 at the margin, 1 at contact.  Mapping it back through the score transform
    keeps one unit for the head: steps.
    """
    tau = _tau(horizon)
    safe = _CFG["ttc_safe"] if ttc_safe is None else max(0.1, float(ttc_safe))
    ttc = np.asarray(min_ttc, dtype=np.float32).reshape(-1)
    p = np.clip(1.0 - ttc / safe, 0.0, 1.0)
    dist = np.full(p.shape, _CFG["cap"], dtype=np.float32)
    ok = p > RISK_FLOOR
    dist[ok] = -tau * np.log(p[ok])
    return np.minimum(dist, _CFG["cap"]).astype(np.float32)


def score_from_distance(distance, horizon=None):
    """The control-time risk score: exp(-distance / tau), in [0, 1]."""
    return np.exp(-np.maximum(np.asarray(distance, dtype=np.float32), 0.0) / _tau(horizon))


def risk_level(score, watch=0.15, warning=0.40, critical=0.70):
    """Discrete level for control/logging (thresholds are on the score)."""
    score = np.asarray(score, dtype=np.float32)
    level = np.zeros(score.shape, dtype=np.int8)
    level[score >= watch] = 1
    level[score >= warning] = 2
    level[score >= critical] = 3
    return level


def annotate_episode(episode, cap=None):
    """Write `risk_dist` and `risk` (steps-to-danger) into an episode in place.

    `risk_dist` is kept pure (crash distance) so the collision part can be
    evaluated on its own; `risk` is what the head regresses.

    Unknown future near a timeout or an unfinished episode is censored through
    `risk_valid`, rather than supervised as safe. Cached labels also record the
    mapping version so changing horizon/TTC settings cannot silently reuse them.
    """
    if "collision" not in episode:
        return episode
    crash = np.asarray(episode["collision"]).reshape(-1)
    if not np.isfinite(crash).all():
        raise ValueError("collision labels must be finite.")
    length = len(crash)
    if length != len(episode["reward"]):
        raise ValueError("collision and reward lengths must match.")
    cap = _CFG["cap"] if cap is None else float(cap)
    label_id = zlib.crc32(repr((2, _CFG["horizon"], cap, _CFG["ttc_safe"])).encode()) & 0x7fffffff
    if (
        length
        and all(np.shape(episode.get(k)) == (length,)
                for k in ("risk_dist", "risk", "risk_valid", "risk_label_id"))
        and episode["risk_label_id"][0] == label_id
    ):
        return episode

    crash_dist = time_to_collision(crash, cap=cap)
    eff = crash_dist
    if episode.get("min_ttc") is not None:
        ttc = np.asarray(episode["min_ttc"]).reshape(-1)
        if len(ttc) != length:
            raise ValueError("min_ttc and collision lengths must match.")
        if not np.isfinite(ttc).all() or np.any(ttc < 0):
            raise ValueError("min_ttc must be finite and non-negative; use 99 for no hazard.")
        eff = np.minimum(crash_dist, hazard_distance(ttc))
    remaining = length - 1 - np.arange(length)
    terminal = bool(length and np.asarray(episode.get("is_terminal", [False]))[-1])
    valid = (crash_dist < cap) | (remaining >= eff) | terminal
    episode["risk_dist"] = crash_dist.astype(np.float32)
    episode["risk"] = eff.astype(np.float32)
    episode["risk_valid"] = valid.astype(np.float32)
    episode["risk_label_id"] = np.full(length, label_id, dtype=np.int32)
    return episode
