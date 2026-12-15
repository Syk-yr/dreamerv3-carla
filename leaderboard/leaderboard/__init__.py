"""Bidirectional module alias bridge so `leaderboard.leaderboard.*` and `leaderboard.*`
resolve to the exact same module and class instances in `sys.modules` regardless of
working directory or `PYTHONPATH` ordering.
"""
import importlib
import importlib.abc
import importlib.machinery
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

_lb_pkg = sys.modules[__name__]
_lb_pkg.leaderboard = _lb_pkg
sys.modules["leaderboard"] = _lb_pkg
sys.modules["leaderboard.leaderboard"] = _lb_pkg


class _LeaderboardAliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    _PREFIX = "leaderboard.leaderboard."

    def find_spec(self, fullname, path, target=None):
        if fullname == "leaderboard.leaderboard" or fullname.startswith(self._PREFIX):
            return importlib.machinery.ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        if spec.name == "leaderboard.leaderboard":
            sys.modules[spec.name] = _lb_pkg
            return _lb_pkg
        target_name = "leaderboard." + spec.name[len(self._PREFIX) :]
        mod = sys.modules.get(target_name)
        if mod is None:
            mod = importlib.import_module(target_name)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module):
        pass


if not any(type(f).__name__ == "_LeaderboardAliasFinder" for f in sys.meta_path):
    sys.meta_path.insert(0, _LeaderboardAliasFinder())
