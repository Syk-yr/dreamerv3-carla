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
    def __init__(self, carla_sh_str, port=2000, configs=None, t_sleep=5, extra_args="", quality='Epic', run_user=None):
        if quality not in ('Low', 'Epic'):
            raise ValueError('CARLA quality must be Low or Epic')
        self._quality = quality
        self._run_user = run_user
        self._carla_sh_str = carla_sh_str
        self._extra_args = extra_args
        self.port = port
        # self._root_save_dir = root_save_dir
        self._t_sleep = t_sleep
        self.env_configs = []
        self._processes = {}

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

    def check_running(self, port):
        process = self._processes[port]
        if process is not None and isinstance(process.poll(), int):
            raise ConnectionError(f'CARLA exited on port {port} (status {process.returncode})')

    def _launch(self, cfg, *, fallback=False):
        try:
            self._launch_once(cfg, retry=fallback)
        except (RuntimeError, ConnectionError):
            # Unreal can crash after the initial sleep but before RPC is ready.
            # Retry a native crash once, never a busy port or a bad command.
            port = cfg["port"]
            process = self._processes.get(port)
            if process is None or process.poll() not in (-11, 139, -6, 134):
                raise
            log.warning("CARLA port %s exited with %s during launch. Retrying once.",
                        port, process.returncode)
            self._stop_one(port)
            time.sleep(3)
            self._launch_once(cfg, retry=True)

    def _launch_once(self, cfg, retry=False):
        self._check_ports(cfg["port"])
        fps = int(cfg.get('env_configs', {}).get('carla_fps', CARLA_FPS))
        # Preserve the local launch path. In a root container UE4 must
        # run as an unprivileged user in our own process group.
        import os as system
        import shlex
        path = system.path.expanduser(self._carla_sh_str)
        args = shlex.split(self._extra_args)
        # In the remote 0.9.15 build these maps have crashed in load_world
        # with -norenderthread. Keep Town12's separate render-fence workaround.
        town = cfg.get('env_configs', {}).get('carla_map')
        use_threads = (self._run_user and cfg.get('env_id') == 'Bench2Drive-v0'
                       and town in ('Town03', 'Town13', 'Town15'))
        if (retry or use_threads) and '-norenderthread' in args:
            args.remove('-norenderthread')
            log.info("Using default renderer threads for %s on port %s", town, cfg['port'])
        cmd = ['bash', path, f'-fps={fps}', f'-quality-level={self._quality}',
               f'-carla-rpc-port={cfg["port"]}', *args]
        env = system.environ.copy()
        if cfg['gpu'] is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(cfg['gpu'])
        options = {}
        if self._run_user:
            import pwd
            account = pwd.getpwnam(self._run_user)
            if account.pw_uid == 0:
                raise ValueError('CARLA run_user must be non-root')
            if system.geteuid() != account.pw_uid:
                options.update(user=account.pw_uid, group=account.pw_gid, extra_groups=[])
            env.update(HOME=account.pw_dir, USER=account.pw_name, LOGNAME=account.pw_name)
            options['cwd'] = account.pw_dir
            cmd[1] = system.path.abspath(path)
        log.info('CARLA gpu=%s user=%s %s', cfg['gpu'], self._run_user, shlex.join(cmd))
        process = subprocess.Popen(cmd, env=env, start_new_session=True, **options)
        self._processes[cfg['port']] = process
        time.sleep(self._t_sleep)
        self.check_running(cfg["port"])
        if self._on_ready is not None:
            self._on_ready(cfg)

    def start(self, on_ready=None):
        self._on_ready = on_ready
        try:
            for cfg in self.env_configs:
                self._launch(cfg)
        except BaseException:
            self.stop()
            raise

    def restart(self, port, *, fallback=False):
        """Replace only the process group we own for this training slot."""
        if port not in self._processes:
            raise ValueError(f'No owned CARLA process on port {port}')
        cfg = next(c for c in self.env_configs if c['port'] == port)
        self._stop_one(port)
        # The shell may exit before Unreal releases its RPC/streaming sockets.
        # Wait for release, never terminate an unknown listener on these ports.
        deadline = time.monotonic() + 15.0
        while True:
            try:
                self._check_ports(port)
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)
        self._launch(cfg, fallback=fallback)

    def stop(self):
        for port in reversed(list(self._processes)):
            self._stop_one(port)

    def _stop_one(self, port):
        process = self._processes.pop(port)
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
