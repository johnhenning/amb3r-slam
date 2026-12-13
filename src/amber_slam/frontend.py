"""Compatibility alias for slam_lab.frontend."""

import sys
from typing import TYPE_CHECKING

from slam_lab import frontend as _module

if TYPE_CHECKING:
    from slam_lab.frontend import *  # noqa: F403

sys.modules[__name__] = _module
