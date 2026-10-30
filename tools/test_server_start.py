"""Offline check for per-server readiness and no-rendering ordering."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]

def definition(path, name, **namespace):
    tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
    node = next(n for n in tree.body if getattr(n, 'name', None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), namespace)
    return namespace[name]

class StartTests(unittest.TestCase):
    def test_server_order_and_no_rendering(self):
        events = []
        settings = NS(no_rendering_mode=False)
        world = NS(get_settings=lambda: settings,
                   apply_settings=lambda value: events.append(('no_render', value.no_rendering_mode)))
        client = NS(set_timeout=lambda value: None, get_server_version=lambda: '0.9.15',
                    get_world=lambda: world)
        wait = definition('envs/gym_carla_rlbirdview.py', '_wait_carla_ready',
                          carla=NS(Client=lambda host, port: client),
                          _time=NS(time=lambda: 0, sleep=lambda seconds: None))
        manager_cls = definition('envs/carla_gym/utils/server_utils.py', 'CarlaServerManager',
                                 OmegaConf=NS(to_container=copy.deepcopy),
                                 os=NS(setsid=lambda: None),
                                 subprocess=NS(Popen=lambda cmd, **kw: events.append(('launch', cmd))),
                                 time=NS(sleep=lambda seconds: None), kill_carla=lambda port: None,
                                 CARLA_FPS=20, log=Mock())
        manager = manager_cls('CarlaUE4.sh', port=30020, configs=[{'gpu': [0, 0, 0]}], quality='Low')
        manager.start(on_ready=lambda cfg: wait(cfg['port'], no_rendering=True))
        self.assertEqual([event[0] for event in events], ['launch', 'no_render'] * 3)
        self.assertTrue(all(event[1] for event in events if event[0] == 'no_render'))

if __name__ == '__main__':
    unittest.main()
