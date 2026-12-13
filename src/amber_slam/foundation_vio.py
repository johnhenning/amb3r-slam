"""Compatibility alias for slam_lab.foundation_vio."""

import sys
from typing import TYPE_CHECKING

from slam_lab import foundation_vio as _module

if TYPE_CHECKING:
    from slam_lab.foundation_vio import *  # noqa: F403

sys.modules[__name__] = _module
