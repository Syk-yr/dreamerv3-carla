"""Urban-driving reward for CARLA: safety / efficiency / comfort.

This file replaces the carla-roach derived `valeo_action.py` that was in use.
The old version summed a few heterogeneous terms and divided everything by 10,
which made the individual terms incomparable and left two real holes:

  * running a red light / stop sign was **not** punished at all (both the
    terminal flag and the terminal reward were commented out), while standing
    still at a red light *was* punished (-9 per step, because the traffic-light
    part of `desired_speed` was commented out too).  Net effect: the agent was
    paid to run red lights;
  * `terminal_reward` for a crash was about -24 after the /10, i.e. ~30 steps
    of normal driving, so crashing was cheap.

Design (all per-step terms are individually bounded, terminal terms are one-shot):

    reward = w_progress   * r_progress      # [0, 1]   route progress per step
           + w_speed      * r_speed         # [-1, 1]  speed tracking vs safe speed
           + w_time       * r_time          # -1 except a required stop
           + w_headway    * r_headway       # [-1, 0]  TTC / time-headway to lead car
           + w_outside    * r_outside       # [-1, 0]  outside driving lane
           + w_wrong_lane * r_wrong_lane    # [-1, 0]  driving in the opposite lane
           + w_reverse    * r_reverse       # [-1, 0]  moving backwards
           + w_steer      * r_steer_rate    # [-1, 0]  comfort: steering rate
           + w_accel      * r_accel         # [-1, 0]  comfort: longitudinal accel
           + w_jerk       * r_jerk          # [-1, 0]  comfort: jerk
           + w_lat_acc    * r_lat_acc       # [-1, 0]  comfort: lateral accel
           + r_red_light                    # -w_red  one-shot, crossing on red
           + r_stop_sign                    # -w_stop one-shot, rolling a stop sign
           + terminal_reward                # from terminal/valeo.py

Calibration (see tools/reward_probe.py and tools/reward_audit.py):
  * ideal cruise  (v = v_des, centred, smooth)   ~ +1.4 .. +1.55 / step
  * stand still   (not at a light / hazard)      ~ -0.05 / step
  * required stop (safe speed zero, vehicle stopped)  0 before other penalties
  * worst step    (outside lane, closing on car) ~ -3.2
  * crash         (8 m/s into a car)             ~ -100 (≈ 65 steps of driving)
  * success                                      ~ +120

The `v_des` safe-speed profile is min(v_limit, v_curve, v_lead, v_red, v_stop),
i.e. the same shape as an IDM/RSS style planner: curvature limits lateral
acceleration, the lead vehicle is followed at a time headway, and traffic
lights / stop signs produce a braking profile instead of a fixed 9.5 m ramp.
"""

import math

import numpy as np

import carla

import envs.carla_gym.utils.transforms as trans_utils
from envs.carla_gym.core.obs_manager.object_finder.vehicle import ObsManager as OmVehicle
from envs.carla_gym.core.task_actor.common.task_vehicle import TaskVehicle
from envs.carla_gym.utils.constants import CARLA_FPS
from envs.carla_gym.utils.obstacles import obstacle_boxes
from envs.carla_gym.utils.traffic_light import TrafficLightHandler


def _box_entry(x, y, vx, vy, a, b, c, s):
    """First intersection under relative translation, or infinity if the boxes miss.

    Positions and closing velocity are in ego axes. Both oriented rectangles
    must overlap on all four separating axes at the same time.
    """
    u, v = abs(c), abs(s)
    enter, leave = 0., math.inf
    for d, speed, radius in (
        (x, vx, a.x + b.x*u + b.y*v),
        (y, vy, a.y + b.x*v + b.y*u),
        (x*c + y*s, vx*c + vy*s, b.x + a.x*u + a.y*v),
        (y*c - x*s, vy*c - vx*s, b.y + a.x*v + a.y*u),
    ):
        if abs(speed) < 1e-5:
            if abs(d) > radius:
                return math.inf
            continue
        t0, t1 = (d-radius)/speed, (d+radius)/speed
        enter = max(enter, min(t0, t1))
        leave = min(leave, max(t0, t1))
        if leave < enter:
            return math.inf
    return enter


DEFAULT_WEIGHTS = {
    # ---- efficiency ------------------------------------------------------
    "w_progress": 1.0,      # route progress, normalised by v_max * dt
    "w_speed": 0.6,         # speed tracking error
    "w_time": 0.05,         # constant cost per step (subtracted)
    # ---- safety ----------------------------------------------------------
    "w_headway": 1.0,       # TTC / time headway violation
    "w_overspeed": 0.8,     # exceeding the safe speed (light / lead / curve)
    "w_outside": 2.0,       # outside the driving lane (real infraction, dominates)
    "w_wrong_lane": 1.5,    # against the traffic direction
    "w_reverse": 0.5,       # rolling backwards
    "w_red": 20.0,          # one-shot: crossing a red light
    "w_stop": 12.0,         # one-shot: rolling a stop sign
    # ---- comfort ---------------------------------------------------------
    "w_steer": 0.25,        # steering rate
    "w_accel": 0.15,        # longitudinal acceleration
    "w_jerk": 0.10,         # jerk
    "w_lat_acc": 0.25,      # lateral acceleration
    # ---- lane keeping (continuous, gives a gradient before `outside_lane`
    #      fires at lane_width/2 + 1.3 m) ----------------------------------
    "w_lateral": 0.60,      # lateral offset to the route centre line
    "w_heading": 0.30,      # heading error to the route
    "lat_tol": 0.35,        # m, free play around the centre line
    "lat_span": 1.50,       # m, penalty saturates at lat_tol + lat_span
    "psi_tol_deg": 5.0,     # deg, free play in heading
    "psi_span_deg": 40.0,   # deg, penalty saturates at psi_tol_deg + psi_span_deg
    # ---- safe-speed profile ---------------------------------------------
    "v_max": 8.0,           # m/s (~27 km/h), route speed limit
    "v_min_curve": 2.5,     # m/s, never plan slower than this on a curve
    "a_lat_max": 2.0,       # m/s^2 allowed lateral acceleration
    "a_brake": 3.0,         # m/s^2 comfortable braking for the light/stop profile
    "ttc_min": 2.0,         # s, time-to-collision below which we penalise
    "thw_min": 1.0,         # s, time headway below which we penalise
    "thw_target": 1.2,      # s, headway the lead-vehicle speed profile keeps
    "follow_gain": 0.6,     # 1/s, how fast v_des reacts to headway error
    "steer_rate_max": 1.5,  # 1/s, steering rate that saturates the comfort term
    "accel_max": 3.0,       # m/s^2, acceleration that saturates the comfort term
    "jerk_max": 15.0,       # m/s^3
    "lat_acc_max": 2.0,     # m/s^2
    "pedestrian_buffer": 1.5,  # additional gap ahead of the front bumper, m
    "lead_horizon": 25.0,   # centre distance: includes both vehicle half-lengths
    "tl_dist_threshold": 18.0,  # m, traffic-light lookahead distance
    # ---- P1: soft-gated legal detour around static/slow ego-lane obstacles
    "detour_gate_enable": False,
    "detour_block_dist": 18.0,
    "detour_oncoming_ttc": 2.5,
    "detour_lat_tol": 3.8,
    "detour_psi_tol_deg": 35.0,
    # ---- P1: anti-intersection-deadlock progressive idle penalty
    "w_idle": 0.0,
    "idle_v_des_min": 1.5,
    "idle_v_long_max": 0.25,
    "idle_v_resume": 0.5,
    "idle_grace_steps": 15,
    "idle_ramp_steps": 35,
    "idle_min_pen": 0.15,
    "idle_max_pen": 0.50,
}


class ValeoAction(object):
    """Per-step reward with an explicit, auditable breakdown."""

    def __init__(self, ego_vehicle, **weights):
        self._ego_vehicle: TaskVehicle = ego_vehicle

        unknown = set(weights) - set(DEFAULT_WEIGHTS)
        if unknown:
            raise ValueError(
                f"Unknown reward kwargs {sorted(unknown)}; "
                f"known keys are {sorted(DEFAULT_WEIGHTS)}"
            )
        self._w = dict(DEFAULT_WEIGHTS)
        self._w.update(weights)
        if self._w['v_max'] <= 0 or self._w['a_brake'] <= 0:
            raise ValueError('v_max and a_brake must be positive')

        # 25 m detection range: the TTC term needs ~2 s of headway at city speed.
        self.om_vehicle = OmVehicle(
            {"max_detection_number": 10, "distance_threshold": self._w["lead_horizon"]}
        )
        self.om_vehicle.attach_ego_vehicle(self._ego_vehicle)

        self._dt = 1.0 / CARLA_FPS
        self.reset()

        self._tl_offset = -0.8 * self._ego_vehicle.vehicle.bounding_box.extent.x

    # ------------------------------------------------------------------ state
    def reset(self):
        """Clear the per-episode memory (called by the env on every reset)."""
        self._last_action = np.zeros(2)
        self._last_speed = 0.0
        self._last_accel = 0.0
        self._last_yaw = None
        self._last_ev_loc = None
        self._time_since_move = 0.0
        self._idle_steps = 0
        self._has_last_action = False

    def _detour_gate(self, ev_transform, wp_transform, v_long):
        """Smooth gate m_pass in [0, 1] when a static/slow obstacle blocks the ego lane
        and a passable adjacent/opposing driving lane is clear of oncoming traffic."""
        w = self._w
        if not w.get("detour_gate_enable", False):
            return 0.0, math.inf

        block_dist = float(w["detour_block_dist"])
        ttc_safe = float(w["detour_oncoming_ttc"])
        ego_box = self._ego_vehicle.vehicle.bounding_box
        ev_loc = ev_transform.location
        wp_loc = wp_transform.location
        wp_fwd = wp_transform.rotation.get_forward_vector()
        fx, fy = float(wp_fwd.x), float(wp_fwd.y)
        rx, ry = -fy, fx  # right unit vector in CARLA LH frame

        # Check whether an adjacent/opposing driving lane exists at the reference route.
        lane_width = 3.5
        has_passable_lane = False
        try:
            carla_map = self._ego_vehicle.vehicle.get_world().get_map()
            ref_wp = carla_map.get_waypoint(
                wp_loc, project_to_road=True, lane_type=carla.LaneType.Driving
            )
            if ref_wp is not None:
                lane_width = float(ref_wp.lane_width) or 3.5
                for side_wp in (ref_wp.get_left_lane(), ref_wp.get_right_lane()):
                    if side_wp is not None and side_wp.lane_type == carla.LaneType.Driving:
                        has_passable_lane = True
                        break
        except Exception:
            has_passable_lane = False

        if not has_passable_lane:
            return 0.0, math.inf

        block_score = 0.0
        ttc_oncoming = math.inf
        half_lane = 0.5 * lane_width
        for kind, box, velocity in obstacle_boxes(self._ego_vehicle):
            if kind in ("ego", "walker"):
                continue
            dz = abs(box.location.z - ev_loc.z)
            if dz > ego_box.extent.z + box.extent.z + 0.8:
                continue
            dx_ev = box.location.x - ev_loc.x
            dy_ev = box.location.y - ev_loc.y
            s_obs = dx_ev * fx + dy_ev * fy  # along-route distance from ego
            dx_wp = box.location.x - wp_loc.x
            dy_wp = box.location.y - wp_loc.y
            lat_obs = abs(dx_wp * rx + dy_wp * ry)  # lateral distance from reference route
            obs_rad = max(float(box.extent.x), float(box.extent.y))
            obs_speed = math.hypot(float(velocity.x), float(velocity.y))

            # 1) Static or very slow obstacle blocking the ego reference lane
            if (kind == "static" or obs_speed < 1.5) and lat_obs <= half_lane + min(obs_rad, 1.5):
                s_front = s_obs - obs_rad - float(ego_box.extent.x)
                s_rear = s_obs + obs_rad + float(ego_box.extent.x)
                if s_front <= block_dist and s_rear >= -6.0:
                    # Smooth ramp in [block_dist-4 .. block_dist] and ramp out [-6 .. -2]
                    ramp_in = float(np.clip((block_dist - s_front) / 4.0, 0.0, 1.0))
                    ramp_out = float(np.clip((s_rear + 6.0) / 4.0, 0.0, 1.0))
                    block_score = max(block_score, min(ramp_in, ramp_out))

            # 2) Dynamic oncoming vehicle approaching in adjacent/opposing lane ahead
            if kind == "vehicle" and obs_speed >= 0.5 and s_obs > 0.0 and s_obs <= w["lead_horizon"] + 8.0:
                v_along = float(velocity.x) * fx + float(velocity.y) * fy
                if v_along < -0.5 and lat_obs <= lane_width * 2.0:
                    closing = max(0.5, max(0.0, v_long) - v_along)
                    gap = max(0.0, s_obs - obs_rad - float(ego_box.extent.x))
                    ttc_oncoming = min(ttc_oncoming, gap / closing)

        if block_score <= 0.0:
            return 0.0, ttc_oncoming

        if math.isfinite(ttc_oncoming):
            safe_oncoming = float(np.clip((ttc_oncoming - ttc_safe) / 1.5, 0.0, 1.0))
        else:
            safe_oncoming = 1.0
        return float(np.clip(block_score * safe_oncoming, 0.0, 1.0)), ttc_oncoming

    # ------------------------------------------------------------- utilities
    def _conflicts(self, transform, speed, lateral, detour_gate=0.0):
        """Use one geometric query for the speed cap, headway and replay TTC."""
        w = self._w
        limit = w["v_max"]
        ttc = thw = math.inf
        yaw = math.radians(transform.rotation.yaw)
        co, si = math.cos(yaw), math.sin(yaw)
        ego_box = self._ego_vehicle.vehicle.bounding_box
        center = transform.transform(carla.Location(ego_box.location))
        for kind, box, velocity in obstacle_boxes(self._ego_vehicle):
            if kind == 'ego':
                continue
            delta = box.location - center
            if abs(delta.z) > ego_box.extent.z + box.extent.z + .5:
                continue
            x, y = delta.x*co + delta.y*si, delta.y*co - delta.x*si
            if x <= 0 or x > w["lead_horizon"] + box.extent.x or abs(y) > w["lead_horizon"]:
                continue
            vx, vy = velocity.x*co + velocity.y*si, velocity.y*co - velocity.x*si
            angle = math.radians(box.rotation.yaw) - yaw
            c, s = math.cos(angle), math.sin(angle)
            args = ego_box.extent, box.extent, c, s
            hit = _box_entry(x, y, speed-vx, lateral-vy, *args)
            ttc = min(ttc, hit)
            # A unit-speed sweep gives bumper clearance even at a standstill.
            # Use the travel direction so a clear detour releases the cap.
            gap = _box_entry(x, y, 1., lateral/max(speed, 1.), *args)
            if math.isfinite(gap) and (kind == 'static' or vx*vx + vy*vy < .09):
                static_cap = math.sqrt(2*w["a_brake"]*max(0., gap-2.))
                if detour_gate > 0.0 and hit >= w["ttc_min"] and gap > 1.5:
                    # Do not let a static obstacle being legally bypassed crush safe_fraction to 0.
                    static_cap = max(static_cap, detour_gate * min(w["v_max"], 4.5))
                limit = min(limit, static_cap)
                thw = min(thw, gap/max(speed, .1))
            elif kind == 'vehicle' and c > .7 and abs(vy) < 1. and math.isfinite(gap):
                target = max(2., w["thw_target"]*max(speed, 0.))
                limit = min(limit, max(0., vx + (gap-target)*w["follow_gain"]) if gap > 1. else 0.)
                thw = min(thw, gap/max(speed, .1))
            elif hit < w["ttc_min"]:
                # Crossing and oncoming traffic can be outside the lane now.
                limit = min(limit, math.sqrt(2*w["a_brake"]*max(0., speed*hit-2.)))
        return limit, ttc, thw

    def _safe_speed(self, ev_transform, ev_speed, lateral, light_state, light_loc, detour_gate=0.0):
        """min(v_limit, v_curve, v_lead, v_red, v_stop): an IDM/RSS-like profile."""
        w = self._w
        v_des = w["v_max"]
        details = {"v_limit": v_des, "v_curve": v_des, "v_lead": v_des, "v_light": v_des, "v_stop": v_des}

        # --- curvature ----------------------------------------------------
        try:
            route_plan = self._ego_vehicle.route_plan
            if len(route_plan) >= 6:
                wp0 = route_plan[0][0].transform
                wp1 = route_plan[5][0].transform
                ds = np.linalg.norm(
                    [wp1.location.x - wp0.location.x, wp1.location.y - wp0.location.y]
                )
                if ds > 0.5:
                    dpsi = np.deg2rad(
                        abs(trans_utils.cast_angle(wp1.rotation.yaw - wp0.rotation.yaw))
                    )
                    kappa = dpsi / ds
                    if kappa > 1e-3:
                        v_curve = np.sqrt(w["a_lat_max"] / kappa)
                        details["v_curve"] = float(
                            np.clip(v_curve, w["v_min_curve"], w["v_max"])
                        )
        except (AttributeError, IndexError, TypeError):
            pass
        v_des = min(v_des, details["v_curve"])

        details["v_lead"], details["ttc"], details["thw"] = self._conflicts(
            ev_transform, ev_speed, lateral, detour_gate=detour_gate)
        v_des = min(v_des, details["v_lead"])

        # Match the stop/stuck check for a pedestrian crossing the ego lane.
        details["v_pedestrian"] = w["v_max"]
        pedestrian = self._ego_vehicle.info_criteria.get("pedestrian_hazard")
        if pedestrian is not None and pedestrian[0] > 0:
            gap = (float(pedestrian[0]) - self._ego_vehicle.vehicle.bounding_box.extent.x
                   - w["pedestrian_buffer"])
            details["v_pedestrian"] = min(w["v_max"], np.sqrt(2 * w["a_brake"] * max(gap, 0.)))
            v_des = min(v_des, details["v_pedestrian"])

        # --- traffic light ------------------------------------------------
        if light_state in (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow):
            if light_loc is not None:
                # Stop the front bumper before the line, not the rear axle.
                dist = float(light_loc[0]) - self._ego_vehicle.vehicle.bounding_box.extent.x
                v_light = np.sqrt(2.0 * w["a_brake"] * max(0.0, dist - 1.0))
                details["v_light"] = float(np.clip(v_light, 0.0, w["v_max"]))
                if dist < 2.0:
                    details["v_light"] = 0.0
        v_des = min(v_des, details["v_light"])

        # --- stop sign ----------------------------------------------------
        try:
            stop_sign = self._ego_vehicle.criteria_stop._target_stop_sign
            if stop_sign is not None and not self._ego_vehicle.criteria_stop._stop_completed:
                trans = stop_sign.get_transform()
                loc_in_world = trans.transform(stop_sign.trigger_volume.location)
                loc_in_ev = trans_utils.loc_global_to_ref(loc_in_world, ev_transform)
                dist = float(np.linalg.norm([loc_in_ev.x, loc_in_ev.y]))
                v_stop = np.sqrt(2.0 * w["a_brake"] * max(0.0, dist - 1.0))
                details["v_stop"] = float(np.clip(v_stop, 0.0, w["v_max"]))
                if dist < 2.0:
                    details["v_stop"] = 0.0
        except (AttributeError, TypeError):
            pass
        v_des = min(v_des, details["v_stop"])

        return float(np.clip(v_des, 0.0, w["v_max"])), details

    # ------------------------------------------------------------------ main
    def get(self, terminal_reward):
        w = self._w
        ego_info = self._ego_vehicle.info_criteria
        ev_transform = self._ego_vehicle.vehicle.get_transform()
        ev_control = self._ego_vehicle.vehicle.get_control()
        ev_vel = self._ego_vehicle.vehicle.get_velocity()
        wp_transform = self._ego_vehicle.get_route_transform()

        yaw = np.deg2rad(ev_transform.rotation.yaw)
        forward_vec = np.array([np.cos(yaw), np.sin(yaw)])
        vel_vec = np.array([ev_vel.x, ev_vel.y])
        v_long = float(np.dot(vel_vec, forward_vec))
        lateral = float(np.dot(vel_vec, [-forward_vec[1], forward_vec[0]]))
        speed = float(np.linalg.norm(vel_vec))

        light_state, light_loc, _ = TrafficLightHandler.get_light_state(
            self._ego_vehicle.vehicle, offset=self._tl_offset,
            dist_threshold=float(w["tl_dist_threshold"]),
        ) if getattr(TrafficLightHandler, "num_tl", 0) else (None, None, None)

        m_pass, ttc_oncoming = self._detour_gate(ev_transform, wp_transform, v_long)
        v_des, v_details = self._safe_speed(
            ev_transform, v_long, lateral, light_state, light_loc, detour_gate=m_pass
        )

        # ---------------------------------------------------------- efficiency
        psi_err = abs(np.deg2rad(trans_utils.cast_angle(ev_transform.rotation.yaw - wp_transform.rotation.yaw)))
        ev_xy = np.array([ev_transform.location.x, ev_transform.location.y])
        wp_forward = wp_transform.rotation.get_forward_vector()
        if self._last_ev_loc is None:
            ds_along = 0.0
        else:
            d_xy = ev_xy - self._last_ev_loc
            if float(np.linalg.norm(d_xy)) > 3.0 * w["v_max"] * self._dt:
                ds_along = 0.0  # teleport (episode reset)
            else:
                # signed projection on the route direction: reversing or moving
                # sideways earns nothing, only forward progress does
                ds_along = max(0.0, float(d_xy[0] * wp_forward.x + d_xy[1] * wp_forward.y))
        self._last_ev_loc = ev_xy
        # Credit only progress that the safe-speed profile permits. Otherwise
        # progress + speed can outweigh the saturated overspeed penalty.
        safe_fraction = v_des / w["v_max"]
        r_progress = float(np.clip(ds_along / (w["v_max"] * self._dt), 0.0, safe_fraction))

        # Efficiency: cruise credit, capped by the currently permitted speed.
        err = v_long - w["v_max"]
        if err <= 0.0:
            r_speed = 1.0 - abs(err) / w["v_max"]
        else:
            r_speed = 1.0 - 2.0 * abs(err) / w["v_max"]
        r_speed = float(np.clip(r_speed, -1.0, 1.0))
        r_speed = min(r_speed, safe_fraction)

        # safety: never exceed the *safe* speed (lead car / curve / light / stop).
        # This is one-sided on purpose: going slower than the safe speed is always
        # allowed, so stopping at a red light is not punished.
        excess = max(0.0, v_long - v_des)
        r_overspeed = -float(np.clip(excess / (0.3 * w["v_max"]), 0.0, 1.0))

        # Waiting on a free road costs time; a required stop has neutral time cost.
        r_time = 0.0 if v_des < 0.1 and abs(v_long) < 0.1 else -1.0

        # Anti-intersection-deadlock progressive idle penalty: strictly 0 during mandatory stops.
        if v_des < 0.2 or v_long >= w["idle_v_resume"] or v_des < w["idle_v_des_min"]:
            self._idle_steps = 0
            r_idle = 0.0
        elif v_long < w["idle_v_long_max"]:
            self._idle_steps += 1
            grace = int(w["idle_grace_steps"])
            if self._idle_steps > grace:
                ramp = max(1.0, float(w["idle_ramp_steps"]))
                frac = min(1.0, (self._idle_steps - grace - 1) / ramp)
                r_idle = -(float(w["idle_min_pen"]) + (float(w["idle_max_pen"]) - float(w["idle_min_pen"])) * frac)
            else:
                r_idle = 0.0
        else:
            r_idle = 0.0

        # -------------------------------------------------------------- safety
        ttc, thw = v_details["ttc"], v_details["thw"]
        r_headway = 0.0
        if ttc < w["ttc_min"]:
            r_headway -= (w["ttc_min"] - ttc) / w["ttc_min"]
        if thw < w["thw_min"]:
            r_headway -= .5 * (w["thw_min"] - thw) / w["thw_min"]
        r_headway = float(np.clip(r_headway, -1.0, 0.0))

        outside = ego_info.get("outside_route_lane") or {}
        r_outside = -1.0 if outside.get("outside_lane") else 0.0
        r_wrong_lane = (-1.0 if outside.get("wrong_lane") else 0.0) * (1.0 - m_pass)
        r_reverse = -1.0 if v_long < -0.5 else 0.0

        # continuous lane keeping: shaped so the agent gets a gradient *before*
        # the binary `outside_lane` flag fires at lane_width/2 + 1.3 m
        lat = self._lateral(ev_transform, wp_transform)
        lat_tol = w["lat_tol"] + m_pass * (w["detour_lat_tol"] - w["lat_tol"])
        psi_tol_deg = w["psi_tol_deg"] + m_pass * (w["detour_psi_tol_deg"] - w["psi_tol_deg"])
        r_lateral = -float(np.clip((lat - lat_tol) / w["lat_span"], 0.0, 1.0))
        r_heading = -float(np.clip((np.rad2deg(psi_err) - psi_tol_deg) / w["psi_span_deg"],0.0,1.0,))

        # one-shot event penalties: cheap to compute, impossible to farm
        r_red_light = -1.0 if ego_info.get("run_red_light") is not None else 0.0
        stop_info = ego_info.get("run_stop_sign")
        r_stop_sign = -1.0 if (stop_info is not None and stop_info.get("event") == "run") else 0.0

        # ------------------------------------------------------------- comfort
        action = np.array([ev_control.throttle if ev_control.throttle > 0.0 else -ev_control.brake, ev_control.steer,],dtype=np.float64,)
        if self._has_last_action:
            d_steer = action[1] - self._last_action[1]
        else:
            d_steer = 0.0
        r_steer_rate = -float(
            np.clip(abs(d_steer) / self._dt / w["steer_rate_max"], 0.0, 1.0)
        )

        accel = (v_long - self._last_speed) / self._dt
        jerk = (accel - self._last_accel) / self._dt
        r_accel = -float(
            np.clip((abs(accel) - 0.5 * w["accel_max"]) / (0.5 * w["accel_max"]), 0.0, 1.0)
        )
        r_jerk = -float(np.clip((abs(jerk) - 0.5 * w["jerk_max"]) / w["jerk_max"], 0.0, 1.0))
        # lateral acceleration = v * yaw_rate (no extra state needed)
        if self._last_yaw is None:
            yaw_rate = 0.0
        else:
            yaw_rate = abs(np.deg2rad(trans_utils.cast_angle(ev_transform.rotation.yaw - self._last_yaw))) / self._dt
        lat_acc = abs(v_long) * yaw_rate
        r_lat_acc = -float(np.clip((lat_acc - w["lat_acc_max"]) / w["lat_acc_max"], 0.0, 1.0))

        # -------------------------------------------------------------- total
        # weighted contributions: this dict *is* the reward decomposition, so
        # `sum(terms.values()) + terminal_reward == reward` by construction and
        # every logged value is already in reward units (no raw/weighted mix).
        terms = {
            "reward_progress": w["w_progress"] * r_progress,
            "reward_speed": w["w_speed"] * r_speed,
            "reward_time": w["w_time"] * r_time,
            "reward_idle": w["w_idle"] * r_idle,
            "reward_overspeed": w["w_overspeed"] * r_overspeed,
            "reward_headway": w["w_headway"] * r_headway,
            "reward_outside_lane": w["w_outside"] * r_outside,
            "reward_wrong_lane": w["w_wrong_lane"] * r_wrong_lane,
            "reward_reverse": w["w_reverse"] * r_reverse,
            "reward_lateral": w["w_lateral"] * r_lateral,
            "reward_heading": w["w_heading"] * r_heading,
            "reward_red_light": w["w_red"] * r_red_light,
            "reward_stop_sign": w["w_stop"] * r_stop_sign,
            "reward_steer_rate": w["w_steer"] * r_steer_rate,
            "reward_accel": w["w_accel"] * r_accel,
            "reward_jerk": w["w_jerk"] * r_jerk,
            "reward_lat_acc": w["w_lat_acc"] * r_lat_acc,
        }
        reward = float(sum(terms.values()) + terminal_reward)

        # remember state for the next step
        self._last_action = action
        self._last_speed = v_long
        self._last_accel = accel
        self._last_yaw = ev_transform.rotation.yaw
        self._has_last_action = True

        debug_texts = [
            f'v:{v_long:4.1f}/{v_des:4.1f} des lat:{lat:4.2f} psi:{np.rad2deg(psi_err):4.0f}',
            f'r_prog:{r_progress:4.2f} r_spd:{r_speed:5.2f} r_ovs:{r_overspeed:5.2f} r_hw:{r_headway:5.2f}',
            f'r_lane:{(terms["reward_lateral"] + terms["reward_heading"] + terms["reward_outside_lane"] + terms["reward_wrong_lane"]):5.2f}'
            f' r_cft:{(terms["reward_steer_rate"] + terms["reward_accel"] + terms["reward_jerk"] + terms["reward_lat_acc"]):5.2f}',
            f'r_evt:{(terms["reward_red_light"] + terms["reward_stop_sign"]):5.2f}'
            f' term:{terminal_reward:7.1f} sum:{reward:6.2f}',
        ]
        reward_debug = {
            "debug_texts": debug_texts,
            "reward": reward,
            **terms,
            # terminal & state, for auditing
            "terminal_reward": terminal_reward,
            "v_long": v_long,
            "v_des": v_des,
            "v_curve": v_details["v_curve"],
            "v_lead": v_details["v_lead"],
            "v_light": v_details["v_light"],
            "v_stop": v_details["v_stop"],
            "v_pedestrian": v_details["v_pedestrian"],
            "ttc": min(ttc, 99.0),
            "thw": min(thw, 99.0),
            "lat_acc": lat_acc,
            "lat": lat,
            "psi_err_deg": float(np.rad2deg(psi_err)),
            "light_state": -1 if light_state is None else int(getattr(light_state, "value", -1)),
            "light_name": "None" if light_state is None else str(getattr(light_state, "name", light_state)),
            "detour_gate": float(m_pass),
            "legal_detour": bool(m_pass >= 0.5 and outside.get("wrong_lane") and not outside.get("outside_lane")),
            "ttc_oncoming": min(float(ttc_oncoming), 99.0),
            "idle_steps": int(self._idle_steps),
        }
        return float(reward), reward_debug

    @staticmethod
    def _lateral(ev_transform, wp_transform):
        d_vec = ev_transform.location - wp_transform.location
        forward = wp_transform.rotation.get_forward_vector()
        right = np.array([-forward.y, forward.x], dtype=np.float32)
        return float(abs(np.dot(right, np.array([d_vec.x, d_vec.y], dtype=np.float32))))
