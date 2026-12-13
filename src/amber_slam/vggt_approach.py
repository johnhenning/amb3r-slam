"""Compatibility alias for slam_lab.vggt_approach."""

import sys
from typing import TYPE_CHECKING

from slam_lab import vggt_approach as _module

if TYPE_CHECKING:
    from slam_lab.vggt_approach import *  # noqa: F403

sys.modules[__name__] = _module
