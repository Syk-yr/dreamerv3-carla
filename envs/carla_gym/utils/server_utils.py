"""Adapted from https://github.com/zhejz/carla-roach CC-BY-NC 4.0 license."""

import signal
import subprocess
import os
import time
from omegaconf import OmegaConf
import logging
log = logging.getLogger(__name__)

from envs.carla_gym.utils.constants import CARLA_FPS

SHUTDOWN_TIMEOUT = 5


def kill_carla(port=2005):
    # The command below kills ALL carla processes
    #kill_process = subprocess.Popen('killall -9 -r CarlaUE4-Linux', shell=True)

    # This one only kills processes linked to a certain port
    kill_process = subprocess.Popen(f'fuser -k {port}/tcp', shell=True)
    log.info(f"Killed Carla Servers on port {port}!")
    kill_process.wait()
    time.sleep(1)


class CarlaServerManager():
    def __init__(self, carla_sh_str, port=2000, configs=None, t_sleep=5, extra_args="", quality='Epic'):
        if quality not in ('Low', 'Epic'):
            raise ValueError('CARLA quality must be Low or Epic')
        self._quality = quality
        self._carla_sh_str = carla_sh_str
        self._extra_args = extra_args
        self.port = port
        # self._root_save_dir = root_save_dir
        self._t_sleep = t_sleep
        self.env_configs = []
        self._processes = []

        if configs is None:
            cfg = {
                'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'port': port,
            }
            self.env_configs.append(cfg)
        else:
            for cfg in configs:
                for gpu in cfg['gpu']:
                    single_env_cfg = OmegaConf.to_container(cfg)
                    single_env_cfg['gpu'] = gpu
                    single_env_cfg['port'] = port
                    self.env_configs.append(single_env_cfg)
                    port += 5

    @staticmethod
    def _check_ports(port):
        import socket

        for number in (port, port + 1, port + 2, port + 6000):
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    probe.bind(('', number))
                except OSError as exc:
                    raise RuntimeError(f'CARLA port {number} unavailable, refusing to kill its owner') from exc

    def start(self, on_ready=None):
        try:
            for cfg in self.env_configs:
                self._check_ports(cfg["port"])
                fps = int(cfg.get('env_configs', {}).get('carla_fps', CARLA_FPS))
                cmd = (f'CUDA_VISIBLE_DEVICES={cfg["gpu"]} bash {self._carla_sh_str} '
                       f'-fps={fps} -quality-level={self._quality} '
                       f'-carla-rpc-port={cfg["port"]} {self._extra_args}')
                log.info(cmd)
                self._processes.append(subprocess.Popen(cmd, shell=True, start_new_session=True))
                time.sleep(self._t_sleep)
                if on_ready is not None:
                    on_ready(cfg)
        except BaseException:
            self.stop()
            raise

    def stop(self):
        while self._processes:
            process = self._processes.pop()
            try:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=SHUTDOWN_TIMEOUT)
                except subprocess.TimeoutExpired:
                    pass
                # The launcher can exit before the Unreal process in its group.
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
