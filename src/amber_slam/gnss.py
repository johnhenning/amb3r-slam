"""Compatibility alias for slam_lab.gnss."""

import sys
from typing import TYPE_CHECKING

from slam_lab import gnss as _module

if TYPE_CHECKING:
    from slam_lab.gnss import *  # noqa: F403

sys.modules[__name__] = _module
