"""Bidirectional module alias bridge between `srunner.*` and `scenario_runner.srunner.*`.
Ensures `CarlaDataProvider`, `TrafficEventType`, and all criteria/scenario classes are
singletons across both import prefixes regardless of `sys.path` ordering or import order.
"""
import importlib
import importlib.abc
import importlib.machinery
import sys
import types

_srunner_pkg = sys.modules.get("srunner") or sys.modules[__name__]
sys.modules["srunner"] = _srunner_pkg
sys.modules["scenario_runner.srunner"] = _srunner_pkg

_sr_pkg = sys.modules.get("scenario_runner")
if _sr_pkg is None or not hasattr(_sr_pkg, "__path__"):
    _sr_pkg = types.ModuleType("scenario_runner")
    _sr_pkg.__path__ = []
    sys.modules["scenario_runner"] = _sr_pkg
_sr_pkg.srunner = _srunner_pkg


class _SrunnerAliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    _PREFIX = "scenario_runner.srunner."

    def find_spec(self, fullname, path, target=None):
        if fullname == "scenario_runner.srunner" or fullname.startswith(self._PREFIX):
            return importlib.machinery.ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        if spec.name == "scenario_runner.srunner":
            sys.modules[spec.name] = _srunner_pkg
            return _srunner_pkg
        target_name = "srunner." + spec.name[len(self._PREFIX) :]
        mod = sys.modules.get(target_name)
        if mod is None:
            mod = importlib.import_module(target_name)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module):
        pass


if not any(type(f).__name__ == "_SrunnerAliasFinder" for f in sys.meta_path):
    sys.meta_path.insert(0, _SrunnerAliasFinder())
