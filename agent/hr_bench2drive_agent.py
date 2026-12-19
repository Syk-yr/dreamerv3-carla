"""Privileged HR birdview policy for local Bench2Drive 0.0.4 evaluations."""
import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import gym
import numpy as np
import torch
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track

from agent.dreamer_agent import Dreamer
from envs.carla_gym.core.obs_manager.obs_manager_handler import ObsManagerHandler
from envs.carla_gym.core.task_actor.common.criteria.run_stop_sign import RunStopSign
from envs.carla_gym.core.task_actor.common.task_vehicle import TaskVehicle
from envs.carla_gym.utils.traffic_light import TrafficLightHandler
from envs.gym_carla_rlbirdview import RlBirdviewWrapper


def get_entry_point():
    return 'HRBenchAgent'


@lru_cache(maxsize=1)
def load_policy(manifest):
    """Build the same observation/action spaces as training without starting a Gym world."""
    spec = json.loads(Path(manifest).read_text())
    config = SimpleNamespace(**spec['model_config'])
    config.compile, config.collect_dyn_sample, config.eval_noise, config.envs = False, False, 0., 1
    if config.carla_fps != 10 or config.action_repeat != 1:
        raise ValueError('Expected the 10 Hz HR policy with action_repeat=1')
    env = gym.Env()
    env.obs_configs = spec['observations']
    env.observation_space = ObsManagerHandler(env.obs_configs).observation_space
    wrapped = RlBirdviewWrapper(env, **spec['wrapper'])
    config.num_actions = wrapped.action_space.shape[0]
    agent = Dreamer(wrapped.observation_space, wrapped.action_space, config,
                    SimpleNamespace(step=spec['step']), None).to(config.device)
    agent.load_state_dict(torch.load(spec['weights'], map_location='cpu', weights_only=True), strict=True)
    return agent.eval().requires_grad_(False), spec


class RouteView(TaskVehicle):
    """Only HR route tracking and stop lines. ScenarioRunner owns the ego and all criteria."""
    def __init__(self, vehicle, plan):
        self.vehicle = vehicle
        self.criteria_stop = RunStopSign(vehicle.get_world())
        # The leaderboard supplies ~1 m transforms. HR uses ~2 m waypoints.
        self._global_route = [(SimpleNamespace(transform=t), opt) for t, opt in plan[::2]]
        if len(plan) % 2 == 0:
            self._global_route.append((SimpleNamespace(transform=plan[-1][0]), plan[-1][1]))
        self._route_length = self._compute_route_length(self._global_route)
        self._route_completed = self._route_offset = 0

    def advance(self, step, timestamp):
        self._truncate_global_route_till_local_target()
        self.criteria_stop.tick(self.vehicle, dict(step=step, relative_simulation_time=timestamp))


class HRBenchAgent(AutonomousAgent):
    def set_global_plan(self, gps, world_plan):
        # Keep the dense official route before the base class reduces it to sparse commands.
        self.plan = world_plan

    def setup(self, path_to_conf_file):
        manifest, save_name = path_to_conf_file.rsplit('+', 1)
        self.track = Track.MAP  # Local privileged evaluation, also reads simulator actor boxes.
        self.policy, spec = load_policy(manifest)
        self.hero = spec['hero']
        self.wrapper = spec['wrapper']
        self.masks = spec['observations'][self.hero]['birdview']['masks']
        self.metrics_path = Path(manifest).parent / 'metrics' / save_name / 'metric_info.json'
        self.metrics = {}
        self.frame = 0
        self.state = None
        self.view = RouteView(self.hero_actor, self.plan)
        TrafficLightHandler.reset(self.hero_actor.get_world())
        self.observer = ObsManagerHandler(spec['observations'])
        self.observer.reset({self.hero: self.view})

    def sensors(self):
        return [{'type': 'sensor.speedometer', 'id': 'speed'}]

    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        self.frame += 1
        if self.frame % 2 == 0:  # CARLA at 20 Hz, HR observation history and control at 10 Hz.
            return self.control
        step = self.frame // 2
        self.view.advance(step, timestamp)
        raw = self.observer.get_observation(timestamp)[self.hero]
        obs = RlBirdviewWrapper.process_obs(raw, self.wrapper['input_states'],
                                            train=False, masks=self.masks)
        obs.update(is_first=np.array([self.state is None]), is_terminal=np.array([False]))
        pred, self.state = self.policy(obs, obs['is_first'], self.state, training=False)
        action = pred['action'][0].cpu().numpy()
        if not np.isfinite(action).all() or np.max(np.abs(action)) > 1.00001:
            raise ValueError(f'Invalid HR action: {action}')
        self.control = RlBirdviewWrapper.process_act(action, self.wrapper['acc_as_action'])
        self.metrics[step] = self.get_metric_info()
        return self.control

    def destroy(self):
        if getattr(self, 'metrics', None):
            self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
            self.metrics_path.write_text(json.dumps(self.metrics, allow_nan=False))
        if hasattr(self, 'observer'):
            self.observer.clean()
