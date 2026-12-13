"""Compatibility alias for slam_lab.geometry."""

import sys
from typing import TYPE_CHECKING

from slam_lab import geometry as _module

if TYPE_CHECKING:
    from slam_lab.geometry import *  # noqa: F403

sys.modules[__name__] = _module
