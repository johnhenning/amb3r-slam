"""Compatibility alias for slam_lab.mast3r_fusion."""

import sys
from typing import TYPE_CHECKING

from slam_lab import mast3r_fusion as _module

if TYPE_CHECKING:
    from slam_lab.mast3r_fusion import *  # noqa: F403

sys.modules[__name__] = _module
