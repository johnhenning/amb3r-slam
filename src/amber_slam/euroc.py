"""Compatibility alias for slam_lab.euroc."""

import sys
from typing import TYPE_CHECKING

from slam_lab import euroc as _module

if TYPE_CHECKING:
    from slam_lab.euroc import *  # noqa: F403

sys.modules[__name__] = _module
