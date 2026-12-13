"""Compatibility alias for slam_lab.training."""

import sys
from typing import TYPE_CHECKING

from slam_lab import training as _module

if TYPE_CHECKING:
    from slam_lab.training import *  # noqa: F403

sys.modules[__name__] = _module
