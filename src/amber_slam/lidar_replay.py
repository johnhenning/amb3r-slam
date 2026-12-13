"""Compatibility alias for slam_lab.lidar_replay."""

import sys
from typing import TYPE_CHECKING

from slam_lab import lidar_replay as _module

if TYPE_CHECKING:
    from slam_lab.lidar_replay import *  # noqa: F403

sys.modules[__name__] = _module
