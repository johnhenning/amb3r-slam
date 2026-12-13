"""Compatibility alias for slam_lab.experiment_tracking."""

import sys
from typing import TYPE_CHECKING

from slam_lab import experiment_tracking as _module

if TYPE_CHECKING:
    from slam_lab.experiment_tracking import *  # noqa: F403

sys.modules[__name__] = _module
