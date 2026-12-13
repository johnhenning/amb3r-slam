"""Compatibility alias for slam_lab.fast_lamaa."""

import sys
from typing import TYPE_CHECKING

from slam_lab import fast_lamaa as _module

if TYPE_CHECKING:
    from slam_lab.fast_lamaa import *  # noqa: F403

sys.modules[__name__] = _module
