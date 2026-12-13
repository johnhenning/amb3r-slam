"""Compatibility alias for slam_lab.export."""

import sys
from typing import TYPE_CHECKING

from slam_lab import export as _module

if TYPE_CHECKING:
    from slam_lab.export import *  # noqa: F403

sys.modules[__name__] = _module
