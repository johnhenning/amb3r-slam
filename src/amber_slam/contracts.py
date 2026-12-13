"""Compatibility alias for slam_lab.contracts."""

import sys
from typing import TYPE_CHECKING

from slam_lab import contracts as _module

if TYPE_CHECKING:
    from slam_lab.contracts import *  # noqa: F403

sys.modules[__name__] = _module
