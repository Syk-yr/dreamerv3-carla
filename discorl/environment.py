"""HR integration. All simulator work, including tracking, stays in the HR worker."""
import atexit
import copy
import math
import random
import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np

from envs.carla_gym.envs.bench2drive.catalog import scenario_family
from envs.carla_gym.envs.bench2drive.scene_actors import SceneActorSpawnError
from envs.carla_gym.core.task_actor.ego_vehicle.ego_vehicle_handler import EgoVehicleSpawnError
from envs.gym_carla_rlbirdview import (
    CarlaTrainingEnv, RlBirdviewWrapper, make_env_fn, start_carla_servers, stop_carla_servers,
)
from .control import B2DTracker, HRTracker
from .routes import split_tasks
from .traffic import Traffic, paired_order, scenario_order


def evaluation_order(tasks, seed):
    """Round-robin across scenario families instead of taking a grouped XML prefix."""
    groups = defaultdict(list)
    for index, task in enumerate(tasks):
        groups[task["scenario_type"]].append(index)
    rng = np.random.RandomState(seed)
    groups = [rng.permutation(groups[k]) for k in sorted(groups)]
    rng.shuffle(groups)
    return [int(g[i]) for i in range(max(map(len, groups))) for g in groups if i < len(g)]


class PlannerEnv(RlBirdviewWrapper):
    """Use the same environment, actor population, reward and termination as Dreamer."""
    def __init__(self, env, id_suffix, interval, discount, seed, supports, controller,
                 max_speed, route_split, sampler, traffic, panel=None, occupancy=False, v3_reward=False,
                 v5_lane_grid=False, v5_balanced_reward=False):
        super().__init__(env, id_suffix=id_suffix, acc_as_action=False, task_seed=seed)
        self.interval, self.gamma = interval, discount
        self.controller, self.max_speed = controller, max_speed
        self.seed, self.supports = seed, supports
        self.route_split, self.partitions = route_split, None
        self.sampler, self.traffic, self.panel = sampler, traffic, panel
        self.base = env.unwrapped
        self._occupancy = occupancy
        self._v3_reward = bool(v3_reward)
        self._v5_lane_grid = bool(v5_lane_grid)
        self._v5_balanced_reward = bool(v5_balanced_reward)
        self._clear_stall_ticks = 0
        self._blocked_stall_ticks = 0
        self.dt = 1. / self.base.carla_fps
        self.ticks = round(interval / self.dt)
        if self.ticks < 1 or not math.isclose(self.dt * self.ticks, interval, abs_tol=1e-6):
            raise ValueError("Planner interval must be a whole number of physics steps")
        self.validate_simulation_timing(self.dt)

    def reset(self, global_step=0):
        # global_step is an episode ordinal, also passed through HR's restart path.
        case = self.panel[global_step] if self.eval_mode and self.panel else None
        traffic = self.traffic if case is None else case["traffic"]
        if traffic == "mixed":
            ordinal = global_step
            if not self.eval_mode and self.sampler == "paired":
                ordinal = global_step // (self.supports + 1)
            traffic = "dense" if ordinal % 2 else "standard"
        if case is not None:
            indices = [i for i, task in enumerate(self.base._all_tasks)
                       if int(task["route_id"]) == case["route"]]
            if len(indices) != 1:
                raise ValueError("Expected one HR task for the requested evaluation route")
        elif self.eval_mode:
            if not 0 <= global_step < self.base.num_tasks:
                raise ValueError("Evaluation cannot wrap around the HR catalog")
            indices = [evaluation_order(self.base._all_tasks, self.seed)[global_step]]
        else:
            cycle, substep = divmod(global_step, self.supports + 1)
            query = substep == self.supports
            if self.partitions is None:
                tracks = None
                if self.route_split == "road":
                    tracks = {r.route_id: np.array([(p.x, -p.y) for p in r.points])
                              for r in self.base._routes.values()}
                self.partitions = split_tasks(self.base._all_tasks, self.seed, tracks)
                a, b = self.partitions
                print(f"{self.base.carla_map} {self.route_split} split "
                      f"support={len(a)} query={len(b)}", flush=True)
            if self.sampler == "paired":
                indices = paired_order(self.base._all_tasks, self.partitions, self.seed,
                                       self.supports, cycle, substep)
            else:
                indices = self.partitions[int(query)]
                ordinal = cycle if query else cycle * self.supports + substep
                epoch, offset = divmod(ordinal, len(indices))
                key = self.seed + epoch + int(query)
                order = (scenario_order(self.base._all_tasks, indices, key) if self.sampler == "balanced"
                         else np.random.RandomState(key).permutation(indices))
                indices = np.roll(order, -offset).tolist()
        self.base.set_evaluation(bool(self.eval_mode))
        # HR may replace a failed training spawn. Never cross the route partition.
        for requested in indices[:5]:
            # Python, NumPy, HR scene actors and Traffic Manager are independent RNGs.
            seed = (self.seed + (int(requested) if self.eval_mode else global_step)) % (2**31)
            if case is not None:
                seed = int(case["seed"])
            random.seed(seed)
            np.random.seed(seed)
            self.base._rng.seed(seed)
            self.base._zw_handler._rng.seed(seed)
            self.base._tm.set_random_device_seed(seed)
            self.base.world.reset_all_traffic_lights()
            self.base.set_task_idx(int(requested))
            if traffic == "dense":
                self.base.task["num_zombie_vehicles"] = [32, 40]
            try:
                sensors = super().reset()
            except (EgoVehicleSpawnError, SceneActorSpawnError) as exc:
                if not self.eval_mode or self.base._task_idx != requested:
                    raise
                # HR has exhausted five complete reset attempts and cleaned up.
                # Keep the worker alive for the next case. No observation or score.
                return dict(unavailable=type(exc).__name__ + " " + str(exc),
                            route=int(self.base.task["route_id"]), seed=seed)
            if self.base._task_idx == requested or (self.sampler != "paired" and self.base._task_idx in indices):
                break
        else:
            raise RuntimeError("HR repeatedly replaced a failed scene across the route split")
        if self.controller == "hr":
            self.tracker = HRTracker(self.dt, self.interval, self.vehicle_control_parameters(), self.max_speed)
        else:
            self.tracker = B2DTracker(self.dt, self.interval)
        summary = self.base.episode_summary()
        ego = self.base.ev_handler.ego_vehicles[self._ev_id].vehicle
        self.monitor = Traffic(self.base.world, ego)
        self._clear_stall_ticks = 0
        self._blocked_stall_ticks = 0
        if traffic == "dense" and list(self.base.task["num_zombie_vehicles"]) != [32, 40]:
            traffic = "standard_fallback"
        self.episode = dict(town=self.base.carla_map, route=int(self.base.task["route_id"]),
                            length_m=summary["b2d_route_length_m"],
                            trigger_m=summary["b2d_trigger_distance_m"],
                            scenario=self.base.task["scenario_type"], tasks=self.base.num_tasks,
                            family=scenario_family(self.base.task["scenario_type"]),
                            weather=str(self.base._weather),
                            seed=seed, requested=int(requested), actual=int(self.base._task_idx),
                            traffic=traffic, spawn_sha256=self.monitor.initial,
                            bg_vehicles=len(self.base._zv_handler.zombie_vehicles),
                            bg_walkers=len(self.base._zw_handler.zombie_walkers),
                            actors_expected=len(self.base._pending_actor_specs),
                            actors=int(summary["b2d_scene_actors"]))
        self._prev_controls = None
        return self._frame(sensors)

    def _kinematics(self):
        state = self.state()
        state["pose"] *= np.array([1., -1., -1.])
        return state

    def _frame(self, sensors):
        state = self._kinematics()
        ego = self.base.ev_handler.ego_vehicles[self._ev_id]
        v, a = ego.vehicle.get_velocity(), ego.vehicle.get_acceleration()
        points, junctions = [], []
        for wp, command in ego.route_plan[:80]:
            loc = wp.transform.location
            points.append((loc.x, -loc.y, int(command.value)))
            junctions.append(bool(wp.is_junction))
        return dict(sensors=sensors, pose=state["pose"], frame=state["frame"], time=state["time"],
                    velocity=[v.x, -v.y], acceleration=[a.x, -a.y], prev_controls=self._prev_controls,
                    route=np.asarray(points, dtype=np.float64),
                    junctions=np.asarray(junctions, dtype=bool), episode=self.episode)

    def step(self, trajectory):
        state = self._kinematics()
        start_frame, start_time = state["frame"], state["time"]
        cells = None
        scene_truth = None
        if getattr(self, "_occupancy", False) and not self.eval_mode:
            from .maneuvers import occupied_cells
            cells = occupied_cells(self.base.ev_handler.ego_vehicles[self._ev_id])
        if getattr(self, "_v3_reward", False) and not self.eval_mode:
            from .v3 import extract_scene_truth
            scene_truth = extract_scene_truth(self.base.ev_handler.ego_vehicles[self._ev_id],
                                              v_legal=self.max_speed, v5_lane_grid=self._v5_lane_grid)
        self.tracker.plan(state["pose"], trajectory, start_time)
        discounted, raw, min_ttc = 0., 0., 99.
        controls, distance = [], 0.
        terms = {}
        speed_limits = []
        v_legal_start = None
        for i in range(self.ticks):
            action = self.tracker.control(state["pose"], state["speed"], state["time"])
            controls.append(action.tolist())
            sensors, reward, done, info = super().step(action)
            previous, state = state, self._kinematics()
            self.monitor.tick()
            distance += float(np.linalg.norm(state["pose"][:2] - previous["pose"][:2]))
            if (state["frame"] != start_frame + i + 1 or
                    abs(state["time"] - start_time - (i + 1) * self.dt) > .001):
                raise RuntimeError("Lost a CARLA physics tick within a plan")
            debug = info["reward_debug"]
            if getattr(self, "_v3_reward", False) and v_legal_start is None:
                vmax = float(getattr(self, "max_speed", 8.0))
                v_legal_start = min(float(debug.get("v_light", vmax)),
                                    float(debug.get("v_stop", vmax)),
                                    float(debug.get("v_curve", vmax)), vmax)
            step_reward = float(reward)
            if getattr(self, "_v3_reward", False) and not self.eval_mode:
                from .v3 import multiplicative_tick_reward
                outcome_tick = info["terminal_debug"]["outcome"] if done else "running"
                step_reward, self._clear_stall_ticks, self._blocked_stall_ticks, v3_terms = multiplicative_tick_reward(
                    debug, outcome_tick, float(debug.get("terminal_reward", 0.0)),
                    self._clear_stall_ticks, self._blocked_stall_ticks, self.max_speed,
                    balanced_stall=self._v5_balanced_reward,
                )
                for k_v3, v_v3 in v3_terms.items():
                    terms[k_v3] = terms.get(k_v3, 0.) + float(v_v3)
            raw += step_reward
            discounted += self.gamma ** i * step_reward
            if "v_des" in debug and not self.eval_mode:
                speed_limits.append(float(debug["v_des"]))
            min_ttc = min(min_ttc, float(debug["ttc"]))
            for name, value in debug.items():
                if name.startswith("reward_") or name == "terminal_reward":
                    terms[name] = terms.get(name, 0.) + float(value)
            if done:
                break
        terminal = info["terminal_debug"]
        ended, timeout = bool(terminal["is_terminal"]), bool(info["timeout"])
        if (ended and timeout) or bool(done) != (ended or timeout):
            raise RuntimeError("Inconsistent HR termination flags")
        result = dict(ticks=i + 1, raw=raw, terminal=ended, timeout=timeout,
                      traffic_stats=self.monitor.stats(),
                      used_knots=getattr(self.tracker, "used_knots", len(trajectory)),
                      controls=controls, distance_m=distance, full_interval=(i + 1 == self.ticks),
                      outcome=terminal["outcome"], ttc=min_ttc, terms=terms,
                      completion=float(terminal["end_info"]["route_completion_ratio"]))
        if cells is not None:
            result["occupancy"] = cells
        if scene_truth is not None:
            if v_legal_start is not None:
                scene_truth["v_legal"] = float(v_legal_start)
            result["scene_truth"] = scene_truth
        if speed_limits:
            # Supervision only. Never expose a reward component through the sensor frame.
            result["safe_speed"] = min(speed_limits)
        self._prev_controls = controls
        return self._frame(sensors), discounted, bool(done), result


class PlannerWorker(CarlaTrainingEnv):
    """HR recovery also handles the RGB queue timeout raised after a native crash."""

    def _recover(self, method, step, exc):
        reason = str(exc).strip().split("\n")[-1]
        if reason.startswith(("RuntimeError: RGB sensor timed out waiting for frame ",
                              "RGB sensor timed out waiting for frame ")):
            exc = TimeoutError(reason)
        # HR owns the process group and bounds restarts. A failed step returns None.
        return super()._recover(method, step, exc)


def release_server(manager):
    """The HR launcher can exit several seconds before Unreal releases its sockets."""
    stop_carla_servers(manager.env_configs)
    atexit.unregister(manager.stop)
    port = int(manager.env_configs[0]["port"])
    deadline = time.monotonic() + 15.
    while True:
        try:
            manager._check_ports(port)
            return
        except RuntimeError:
            if time.monotonic() >= deadline:
                # Never touch another listener. A later start checks ownership again.
                print(f"CARLA port group {port} still occupied after shutdown", flush=True)
                return
            time.sleep(.2)


@contextmanager
def simulator(cfg, planner, town_index=0, evaluation=False, panel=None, *,
              wrapper="discorl.environment:PlannerEnv"):
    """Own just one HR server. Refuse busy ports and always release our process group."""
    local = copy.deepcopy(cfg)
    local.train_envs = [local.train_envs[town_index]]
    local.actors[local.ev_id].terminal.kwargs.eval_mode = bool(evaluation)
    local.agent[cfg.planner].env_wrapper = dict(
        entry_point=wrapper,
        kwargs=dict(interval=float(planner.interval), discount=cfg.discount,
                    seed=cfg.seed, supports=cfg.support_episodes, controller=cfg.controller,
                    route_split=cfg.route_split, sampler=cfg.sampler, traffic=cfg.traffic, panel=panel,
                    occupancy=(cfg.credit_profile in ("maneuver", "v3")
                               and cfg.get("use_maneuvers", True) and not evaluation),
                    v5_lane_grid=cfg.get("cf_v5_lane_check", False) and not evaluation,
                    v5_balanced_reward=cfg.get("v5_balanced_reward", False) and not evaluation,
                    v3_reward=cfg.credit_profile == "v3" and not evaluation,
                    max_speed=local.actors[local.ev_id].reward.get("kwargs", {}).get("v_max", 8.)))
    manager = start_carla_servers(local)
    worker = None
    try:
        env, = manager.env_configs
        factory = make_env_fn(local, env, evaluation=evaluation)
        worker = PlannerWorker(factory, manager, env["port"])
        yield worker
    finally:
        try:
            if worker is not None:
                worker.close()
        finally:
            release_server(manager)
