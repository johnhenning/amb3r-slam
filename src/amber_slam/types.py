"""Compatibility alias for slam_lab.types."""

import sys
from typing import TYPE_CHECKING

from slam_lab import types as _module

if TYPE_CHECKING:
    from slam_lab.types import *  # noqa: F403

sys.modules[__name__] = _module
