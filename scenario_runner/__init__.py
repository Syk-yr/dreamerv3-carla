"""Package alias bridge so `scenario_runner.srunner.*` and `srunner.*` resolve
to the exact same module, class, singleton (CarlaDataProvider), and Enum (TrafficEventType)
instances in `sys.modules`.
"""
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import srunner as _srunner  # Triggers scenario_runner/srunner/__init__.py alias bridge

srunner = _srunner
sys.modules[__name__ + ".srunner"] = _srunner
