"""Compatibility alias for slam_lab.association."""

import sys
from typing import TYPE_CHECKING

from slam_lab import association as _module

if TYPE_CHECKING:
    from slam_lab.association import *  # noqa: F403

sys.modules[__name__] = _module
