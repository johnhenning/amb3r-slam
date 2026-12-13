"""Compatibility alias for slam_lab.openvins."""

import sys
from typing import TYPE_CHECKING

from slam_lab import openvins as _module

if TYPE_CHECKING:
    from slam_lab.openvins import *  # noqa: F403

sys.modules[__name__] = _module
