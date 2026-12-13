"""Compatibility alias for slam_lab.preprocess."""

import sys
from typing import TYPE_CHECKING

from slam_lab import preprocess as _module

if TYPE_CHECKING:
    from slam_lab.preprocess import *  # noqa: F403

sys.modules[__name__] = _module
