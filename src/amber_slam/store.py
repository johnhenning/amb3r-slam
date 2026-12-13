"""Compatibility alias for slam_lab.store."""

import sys
from typing import TYPE_CHECKING

from slam_lab import store as _module

if TYPE_CHECKING:
    from slam_lab.store import *  # noqa: F403

sys.modules[__name__] = _module
