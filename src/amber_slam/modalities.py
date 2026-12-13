"""Compatibility alias for slam_lab.modalities."""

import sys
from typing import TYPE_CHECKING

from slam_lab import modalities as _module

if TYPE_CHECKING:
    from slam_lab.modalities import *  # noqa: F403

sys.modules[__name__] = _module
