"""Compatibility alias for slam_lab.data."""

import sys
from typing import TYPE_CHECKING

from slam_lab import data as _module

if TYPE_CHECKING:
    from slam_lab.data import *  # noqa: F403

sys.modules[__name__] = _module
