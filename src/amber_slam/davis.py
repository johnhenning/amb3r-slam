"""Compatibility alias for slam_lab.davis."""

import sys
from typing import TYPE_CHECKING

from slam_lab import davis as _module

if TYPE_CHECKING:
    from slam_lab.davis import *  # noqa: F403

sys.modules[__name__] = _module
