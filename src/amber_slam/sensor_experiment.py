"""Compatibility alias for slam_lab.sensor_experiment."""

import sys
from typing import TYPE_CHECKING

from slam_lab import sensor_experiment as _module

if TYPE_CHECKING:
    from slam_lab.sensor_experiment import *  # noqa: F403

sys.modules[__name__] = _module
