"""Compatibility alias for slam_lab.losses."""

import sys
from typing import TYPE_CHECKING

from slam_lab import losses as _module

if TYPE_CHECKING:
    from slam_lab.losses import *  # noqa: F403

sys.modules[__name__] = _module
