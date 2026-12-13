"""Compatibility alias for slam_lab.runtime."""

import sys
from typing import TYPE_CHECKING

from slam_lab import runtime as _module

if TYPE_CHECKING:
    from slam_lab.runtime import *  # noqa: F403

sys.modules[__name__] = _module
