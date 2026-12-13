"""Compatibility alias for slam_lab.inertial."""

import sys
from typing import TYPE_CHECKING

from slam_lab import inertial as _module

if TYPE_CHECKING:
    from slam_lab.inertial import *  # noqa: F403

sys.modules[__name__] = _module
