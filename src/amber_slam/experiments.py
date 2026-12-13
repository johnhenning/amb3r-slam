"""Compatibility alias for slam_lab.experiments."""

import sys
from typing import TYPE_CHECKING

from slam_lab import experiments as _module

if TYPE_CHECKING:
    from slam_lab.experiments import *  # noqa: F403

sys.modules[__name__] = _module
