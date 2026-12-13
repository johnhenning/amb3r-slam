"""Compatibility alias for slam_lab.adapters."""

import sys
from typing import TYPE_CHECKING

from slam_lab import adapters as _module

if TYPE_CHECKING:
    from slam_lab.adapters import *  # noqa: F403

sys.modules[__name__] = _module
