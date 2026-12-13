"""Compatibility alias for slam_lab.benchmark."""

import sys
from typing import TYPE_CHECKING

from slam_lab import benchmark as _module

if TYPE_CHECKING:
    from slam_lab.benchmark import *  # noqa: F403

sys.modules[__name__] = _module
