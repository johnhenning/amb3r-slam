"""Compatibility alias for slam_lab.sensors."""

import sys
from typing import TYPE_CHECKING

from slam_lab import sensors as _module

if TYPE_CHECKING:
    from slam_lab.sensors import *  # noqa: F403

sys.modules[__name__] = _module
