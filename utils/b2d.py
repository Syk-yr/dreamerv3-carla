"""10 Hz CARLA measurements and episode-level supervision. Never part of policy observations."""
import numpy as np

HORIZONS = (5, 10, 15)
BG_SPEED = 7


def configure(horizons=(5, 10, 15)):
    """Set retrospective B2D supervision horizons in 10 Hz steps."""
    global HORIZONS
    values = tuple(int(h) for h in horizons)
    if not values or any(h <= 0 for h in values) or sorted(values) != list(values) or len(set(values)) != len(values):
        raise ValueError(f"Invalid B2D horizons: {horizons}")
    HORIZONS = values
    return HORIZONS


def measure(env, info, velocity):
    """Keep only same-tick evidence. Collision and lead TTC already live in replay."""
    snap = env.world.get_snapshot()
    if env.carla_fps != 10 or snap.frame != env.timestamp["frame"]:
        raise ValueError("B2D labels require a matching 10 Hz CARLA snapshot")
    speeds = []
    for actor_id in env._zv_handler.zombie_vehicles:
        actor = snap.find(actor_id)
        if actor is not None:
            v = actor.get_velocity()
            speeds.append(np.hypot(v.x, v.y))
    end = info["terminal_debug"]["end_info"]
    lane = info["outside_route_lane"] or {}
    rdebug = info["reward_debug"] or {}
    ttc = rdebug.get("ttc")
    legal_detour = bool(rdebug.get("legal_detour", False))
    row = np.asarray([
        env.timestamp["step"], info["run_red_light"] is not None,
        (info["run_stop_sign"] or {}).get("event") == "run",
        end["outcome"] in ("off_route", "blocked", "stuck"),
        info["route_completion"]["distance_traveled"],
        bool(lane.get("outside_lane") or lane.get("wrong_lane")),
        end["ev_speed"], np.mean(speeds) if speeds else -1.,
        *velocity["acc_xy"], np.deg2rad(velocity["yaw_rate"][0]),
        ttc is not None and np.isfinite(ttc) and ttc >= 0,
        float(legal_detour),
    ], dtype=np.float32)
    if not np.isfinite(row).all():
        raise ValueError("Non-finite B2D measurement")
    return row


def label_episode(ep, horizons=None):
    """Row t predicts actions t+1..t+H. -1 masks missing channels, length 0 masks unknown windows."""
    horizons = tuple(HORIZONS if horizons is None else (int(h) for h in horizons))
    x = np.asarray(ep["b2d_raw"], dtype=np.float32)
    n = len(x)
    if n < 2 or x.ndim != 2 or x.shape[0] != len(ep["reward"]) or x.shape[1] not in (12, 13) or not ep["is_last"][-1] or np.any(ep["is_last"][:-1]):
        raise ValueError("B2D requires one aligned, finished episode")
    # The cache inserts an all-zero reset row. Do not differentiate across resets or gaps.
    continuous = np.r_[False, np.diff(x[:, 0]) == 1]
    continuous[:2] = False
    tick_ok = continuous.copy()
    tick_ok[1] = True  # First transition has no measured predecessor for jerk.
    motion = x[:, 8:11].copy()
    for i in range(2, n):
        if continuous[i]:
            motion[i] = .4 * motion[i] + .6 * motion[i-1]
    ax, ay, yaw = motion.T
    jx, jy, dyaw = (10 * np.diff(motion, axis=0, prepend=motion[:1])).T
    q = np.maximum.reduce([ax / 2.4, -ax / 4.05, abs(ay) / 4.89, abs(jx) / 4.13,
                           np.hypot(jx, jy) / 8.37, abs(yaw) / .95, abs(dyaw) / 1.93])
    discomfort = 1 / (1 + np.exp(np.clip((1 - q) / .15, -50, 50)))
    danger = np.exp(-np.asarray(ep["min_ttc"]) / 2.)
    events = np.column_stack((ep["collision"], x[:, 1:4]))
    ds = x[:, 4].clip(min=0)
    legal_detour = x[:, 12].clip(0, 1) if x.shape[1] >= 13 else np.zeros(n, dtype=np.float32)
    outside = ds * x[:, 5]
    outside_for_progress = ds * x[:, 5] * (1.0 - legal_detour)
    # Discard windows crossing a missing tick. A timeout never certifies its unseen tail.
    offsets = np.arange(1, horizons[-1] + 1)
    # An event at the same physical time has the same severity in every window.
    u = (horizons[-1] + 1 - offsets) / horizons[-1]
    kernel = .5 + .5 * u**2 * (3 - 2*u)
    idx = np.minimum(np.arange(n)[:, None] + offsets, n - 1)
    remaining = n - 1 - np.arange(n)
    terminal = bool(ep["is_terminal"][-1])
    labels = []
    for h in horizons:
        j = idx[:, :h]
        length = np.minimum(h, remaining)
        mask = offsets[:h] <= length[:, None]
        known = ((length == h) | (terminal & (length >= 3))) & (tick_ok[j] | ~mask).all(1)
        risk = (events[j] * (mask * kernel[:h])[:, :, None]).max(1)

        def exposure(values, valid):
            ok = mask & valid[j]
            count = ok.sum(1)
            avg = ((values[j] ** 4 * ok).sum(1) / count.clip(min=1)) ** .25
            return np.where(count >= 3, avg, -1.)

        dist = (ds[j] * mask).sum(1)
        bad = (outside[j] * mask).sum(1)
        bad_progress = (outside_for_progress[j] * mask).sum(1)
        progress = ((dist - bad_progress) / (.8 * length.clip(min=1))).clip(0, 1)
        violation = np.where(dist > 0, bad / dist.clip(min=1e-6), -1.)
        ref = mask & (x[j, BG_SPEED] >= 0)
        bg = (x[j, BG_SPEED] * ref).sum(1)
        ego = (x[j, 6] * ref).sum(1)
        valid = (ref.sum(1) >= 3) & (bg >= .5 * ref.sum(1))
        efficiency = np.where(valid, (ego / bg.clip(min=1e-6)).clip(0, 1), -1.)
        ttc = exposure(danger, x[:, 11] > 0)
        rough = exposure(discomfort, continuous)
        comfort = np.where(rough >= 0, 1 - rough, -1.)
        labels.append(np.column_stack((risk, ttc, progress, violation, efficiency, comfort,
                                       np.where(known, length, 0))))
    result = np.stack(labels, axis=1).astype(np.float32)
    result[result[..., -1] == 0, :-1] = -1.
    return result
