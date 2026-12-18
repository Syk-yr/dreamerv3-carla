"""Episode termination + terminal reward for urban driving in CARLA.

This replaces the carla-roach derived `valeo.py` that was in use.  Two things
were wrong there:

  * the terminal reward was tiny compared to the per-step reward
    (-30 * speed / 10 ~ -24 after the old /10 scaling, i.e. ~30 steps of
    driving), so crashing was cheap;
  * `success` was reported as `c_success or timeout`, which hides *why* an
    episode ended and makes "survived 500 steps" indistinguishable from
    "finished the route".

Design
------
Termination (done) keeps the original physical conditions, now explicit and
configurable:

    collision | off-route (deviation / lateral distance / wrong heading)
    | blocked | stuck | route completed | timeout

Terminal reward is *one-shot* and calibrated against the per-step reward
(~+1.4/step for ideal cruising, see reward/valeo_action.py):

    collision            -w_collision * severity * actor_factor
                         (100 * [0.5..1.0] * {static .8, vehicle 1.0, ped 1.5})
    off route            -w_off_route * severity        (80 * [0.5..1.0])
    blocked              -w_blocked                     (40)
    stuck                -w_stuck                       (30)
    success              +w_success                     (120)
    timeout               0  (surviving the horizon is neutral, not a bonus)

so a crash costs about 65-100 steps of good driving, i.e. it outweighs a whole
short episode's efficiency gain while keeping returns in a sane range.

Red lights / stop signs are *not* terminal by default (config `no_run_rl`,
`no_run_stop`) but they are penalised once, on the exact violating step, in
reward/valeo_action.py (-20 / -12).  If a config does make them terminal, the
event penalty already fired and the terminal adds nothing, to avoid double
counting.

`success` means route completion by default. The optional endless-mode metric
may count a clean timeout, but never a simultaneous failure. `is_terminal`
separates natural terminal states from a time-limit truncation.
"""

import numpy as np

from collections import deque
import carla
import envs.carla_gym.utils.transforms as trans_utils
from envs.carla_gym.core.obs_manager.object_finder.vehicle import ObsManager as OmVehicle
from envs.carla_gym.core.obs_manager.object_finder.pedestrian import ObsManager as OmPedestrian
from envs.carla_gym.utils.hazard_actor import lbc_hazard_vehicle, lbc_hazard_walker
from envs.carla_gym.utils.traffic_light import TrafficLightHandler


class Valeo(object):
    """Follow the valeo paper as close as possible, with calibrated terminals."""

    def __init__(
        self,
        ego_vehicle,
        exploration_suggest=True,
        eval_mode=False,
        max_step=500,
        no_run_rl=False,
        no_run_stop=False,
        is_timeout=False,
        # --- termination thresholds ---------------------------------------
        lat_dist_threshold=6.0,
        lat_angle_threshold=90.0,
        stuck_steps=150,
        stuck_speed=0.2,
        eval_time=100.0,
        # --- terminal reward ----------------------------------------------
        w_collision=100.0,
        w_off_route=80.0,
        w_blocked=40.0,
        w_stuck=30.0,
        w_success=120.0,
        w_timeout=0.0,
        success_counts_timeout=False,
        # --- collision severity -------------------------------------------
        collision_type_factor=(0.8, 1.0, 1.5, 1.0),  # layout, vehicle, pedestrian, other
        collision_speed_ref=10.0,
    ):
        self._ego_vehicle = ego_vehicle
        self._exploration_suggest = exploration_suggest

        self.om_vehicle = OmVehicle(
            {"max_detection_number": 10, "distance_threshold": 15}
        )
        self.om_pedestrian = OmPedestrian(
            {"max_detection_number": 10, "distance_threshold": 15}
        )
        self.om_vehicle.attach_ego_vehicle(self._ego_vehicle)
        self.om_pedestrian.attach_ego_vehicle(self._ego_vehicle)

        self._vehicle_stuck_step = int(stuck_steps)
        if self._vehicle_stuck_step <= 0 or max_step <= 0 or eval_time <= 0:
            raise ValueError("Episode limits must be positive")
        self._vehicle_stuck_counter = 0
        self._vehicle_stuck_speed = float(stuck_speed)
        self._speed_queue = deque(maxlen=10)
        self._tl_offset = -0.8 * self._ego_vehicle.vehicle.bounding_box.extent.x
        self._min_thresh_lat_dist = float(lat_dist_threshold)
        self._lat_angle_threshold = float(lat_angle_threshold)

        self._eval_mode = eval_mode
        self._eval_time = float(eval_time)
        self._max_step = max_step
        self._no_run_rl = no_run_rl
        self._no_run_stop = no_run_stop
        self._is_timeout = is_timeout

        self._w_collision = float(w_collision)
        self._w_off_route = float(w_off_route)
        self._w_blocked = float(w_blocked)
        self._w_stuck = float(w_stuck)
        self._w_success = float(w_success)
        self._w_timeout = float(w_timeout)
        self._success_counts_timeout = bool(success_counts_timeout)
        self._collision_type_factor = tuple(collision_type_factor)
        self._collision_speed_ref = float(collision_speed_ref)

    def reset(self):
        self._vehicle_stuck_counter = 0
        self._speed_queue.clear()

    # ------------------------------------------------------------------ main
    def get(self, timestamp):
        ev_vel = self._ego_vehicle.vehicle.get_velocity()
        ev_speed = float(np.linalg.norm(np.array([ev_vel.x, ev_vel.y])))
        self._speed_queue.append(ev_speed)

        obs_vehicle = self.om_vehicle.get_observation()
        obs_pedestrian = self.om_pedestrian.get_observation()
        hazard_vehicle_loc = lbc_hazard_vehicle(obs_vehicle, proximity_threshold=9.5)
        hazard_ped_loc = lbc_hazard_walker(obs_pedestrian, proximity_threshold=15.0)
        # The reward is evaluated immediately after this check. Share only the
        # current frame's hazard, never a future event or a policy input.
        self._ego_vehicle.info_criteria["pedestrian_hazard"] = hazard_ped_loc

        light_state, light_loc, _ = TrafficLightHandler.get_light_state(
            self._ego_vehicle.vehicle, offset=self._tl_offset, dist_threshold=18.0
        ) if getattr(TrafficLightHandler, "num_tl", 0) else (None, None, None)

        # Done 1: stuck on a free road (a queue behind a red light is not stuck)
        is_free_road = (
            (hazard_vehicle_loc is None)
            and (hazard_ped_loc is None)
            and (light_state is None or light_state == carla.TrafficLightState.Green)
        )
        if is_free_road and np.mean(self._speed_queue) < self._vehicle_stuck_speed:
            self._vehicle_stuck_counter += 1
        else:
            # Only consecutive low-speed frames on a free road count.
            self._vehicle_stuck_counter = 0
        c_vehicle_stuck = self._vehicle_stuck_counter >= self._vehicle_stuck_step

        # Done 2: off route (lateral distance to the route centre line)
        ev_transform = self._ego_vehicle.vehicle.get_transform()
        wp_transform = self._ego_vehicle.get_route_transform()
        d_vec = ev_transform.location - wp_transform.location
        np_d_vec = np.array([d_vec.x, d_vec.y], dtype=np.float32)
        wp_unit_forward = wp_transform.rotation.get_forward_vector()
        np_wp_unit_right = np.array(
            [-wp_unit_forward.y, wp_unit_forward.x], dtype=np.float32
        )
        lat_dist = float(np.abs(np.dot(np_wp_unit_right, np_d_vec)))
        c_lat_dist = lat_dist > self._min_thresh_lat_dist

        # Done 3: heading away from the route (reversing onto the route)
        angle_difference = float(
            np.abs(
                trans_utils.cast_angle(
                    ev_transform.rotation.yaw - wp_transform.rotation.yaw
                )
            )
        )
        c_lat_angle = angle_difference > self._lat_angle_threshold and timestamp["step"] > 3

        # Done 4..7: rule violations / physical events from the criteria
        c_run_rl = (
            self._ego_vehicle.info_criteria["run_red_light"] is not None and self._no_run_rl
        )
        collision_info = self._ego_vehicle.info_criteria["collision"]
        c_collision = collision_info is not None
        stop_info = self._ego_vehicle.info_criteria["run_stop_sign"]
        c_run_stop = (
            stop_info is not None and stop_info.get("event") == "run" and self._no_run_stop
        )
        c_blocked = (self._ego_vehicle.info_criteria["blocked"] is not None
                     and light_state not in (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow))
        c_route_deviation = self._ego_vehicle.info_criteria["route_deviation"] is not None
        failure = bool(c_collision or c_route_deviation or c_lat_dist or c_lat_angle
                       or c_blocked or c_vehicle_stuck or c_run_rl or c_run_stop)
        c_success = bool(
            self._ego_vehicle.info_criteria["route_completion"]["is_route_completed"]
            and not failure
        )

        if self._eval_mode:
            timeout = timestamp["relative_simulation_time"] > self._eval_time
        else:
            timeout = timestamp["step"] >= self._max_step and self._is_timeout

        # A collision/completion at the horizon is a terminal transition.
        # A time limit alone is a truncation and should still bootstrap.
        timeout = bool(timeout and not failure and not c_success)
        done = (
            c_blocked
            or c_route_deviation
            or c_collision
            or timeout
            or c_vehicle_stuck
            or c_lat_dist
            or c_lat_angle
            or c_success
            or c_run_rl
            or c_run_stop
        )

        # ------------------------------------------------- terminal reward
        # severity in [0.5, 1.0]: standing still into a wall hurts less than
        # hitting it at 12 m/s, but never becomes free
        impact_speed = max(ev_speed, self._speed_queue[-2]) if (
            c_collision and len(self._speed_queue) > 1
        ) else ev_speed
        severity = 0.5 + 0.5 * min(impact_speed / self._collision_speed_ref, 1.0)

        terminal_reward = 0.0
        if c_collision:
            collision_type = int(collision_info.get("collision_type", 3))
            factor = self._collision_type_factor[
                max(0, min(collision_type, len(self._collision_type_factor) - 1))
            ]
            terminal_reward -= self._w_collision * severity * float(factor)
        elif c_route_deviation or c_lat_dist or c_lat_angle:
            terminal_reward -= self._w_off_route * severity
        elif c_blocked:
            terminal_reward -= self._w_blocked
        elif c_vehicle_stuck:
            terminal_reward -= self._w_stuck

        if c_success:
            terminal_reward += self._w_success
        elif timeout and not failure:
            terminal_reward += self._w_timeout

        # ------------------------------------------------------- outcome tag
        if c_collision:
            outcome = "collision"
        elif c_route_deviation or c_lat_dist or c_lat_angle:
            outcome = "off_route"
        elif c_blocked:
            outcome = "blocked"
        elif c_vehicle_stuck:
            outcome = "stuck"
        elif c_run_rl:
            outcome = "red_light"
        elif c_run_stop:
            outcome = "stop_sign"
        elif c_success:
            outcome = "completed"
        elif timeout:
            outcome = "timeout"
        else:
            outcome = "running"

        # ------------------------------------------------------ exploration
        exploration_suggest = {"n_steps": 0, "suggest": ("", "")}
        if self._exploration_suggest:
            if c_vehicle_stuck or c_blocked:
                exploration_suggest["n_steps"] = 100
                exploration_suggest["suggest"] = ("go", "")
            if c_lat_dist:
                exploration_suggest["n_steps"] = 100
                exploration_suggest["suggest"] = ("", "turn")
            if c_run_rl or c_collision or c_run_stop:
                exploration_suggest["n_steps"] = 100
                exploration_suggest["suggest"] = ("stop", "")

        # ------------------------------------------------------------- debug
        txt_hazard_veh = (
            "[]"
            if hazard_vehicle_loc is None
            else np.array2string(
                hazard_vehicle_loc[0:2], precision=1, separator=",", suppress_small=True
            )
        )
        txt_hazard_ped = (
            "[]"
            if hazard_ped_loc is None
            else np.array2string(
                hazard_ped_loc[0:2], precision=1, separator=",", suppress_small=True
            )
        )
        txt_hazard_rl = (
            "[]"
            if light_loc is None
            else np.array2string(
                light_loc[0:2], precision=1, separator=",", suppress_small=True
            )
        )

        route_info = self._ego_vehicle.info_criteria["route_completion"]
        route_ratio = float(
            route_info["route_completed_in_m"] / max(route_info["route_length_in_m"], 1e-3)
        )

        debug_texts = [
            f"{self._vehicle_stuck_counter:3}/{self._vehicle_stuck_step}"
            f" fre:{int(is_free_road)} stu:{int(c_vehicle_stuck)} blo:{int(c_blocked)}",
            f"v:{txt_hazard_veh} p:{txt_hazard_ped} {light_state}{txt_hazard_rl}",
            f"ev:{int(self._eval_mode)} col:{int(c_collision)} red:{int(c_run_rl)}"
            f" st:{int(c_run_stop)}",
            f"latd:{int(c_lat_dist)}, {lat_dist:.2f}/{self._min_thresh_lat_dist:.2f}"
            f" ang:{angle_difference:.0f}",
            f"{outcome} rc:{route_ratio:5.2f} term:{terminal_reward:6.1f}",
        ]
        end_info = {
            "c_blocked": c_blocked,
            "c_route_deviation": c_route_deviation,
            "c_collision": c_collision,
            "collision_type": (
                int(collision_info.get("collision_type", 3)) if c_collision else -1
            ),
            "timeout": timeout,
            "c_vehicle_stuck": c_vehicle_stuck,
            "c_lat_dist": c_lat_dist,
            "c_lat_angle": c_lat_angle,
            "c_success": c_success,
            "c_run_red_light": c_run_rl,
            "c_run_stop_sign": c_run_stop,
            "outcome": outcome,
            "route_completion_ratio": route_ratio,
            "lat_dist": lat_dist,
            "angle_difference": angle_difference,
            "ev_speed": ev_speed,
        }
        terminal_debug = {
            "exploration_suggest": exploration_suggest,
            "debug_texts": debug_texts,
            "success": bool(
                c_success or (timeout and self._success_counts_timeout and not failure)
            ),
            "is_terminal": bool(failure or c_success),
            "end_info": end_info,
            "outcome": outcome,
        }
        return done, timeout, float(terminal_reward), terminal_debug
