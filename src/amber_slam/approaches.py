"""Compatibility alias for slam_lab.approaches."""

import sys
from typing import TYPE_CHECKING

from slam_lab import approaches as _module

if TYPE_CHECKING:
    from slam_lab.approaches import *  # noqa: F403

sys.modules[__name__] = _module
