"""Compatibility alias for slam_lab.profiling."""

import sys
from typing import TYPE_CHECKING

from slam_lab import profiling as _module

if TYPE_CHECKING:
    from slam_lab.profiling import *  # noqa: F403

sys.modules[__name__] = _module
