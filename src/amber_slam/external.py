"""Compatibility alias for slam_lab.external."""

import sys
from typing import TYPE_CHECKING

from slam_lab import external as _module

if TYPE_CHECKING:
    from slam_lab.external import *  # noqa: F403

sys.modules[__name__] = _module
