"""Compatibility alias for slam_lab.pseudo."""

import sys
from typing import TYPE_CHECKING

from slam_lab import pseudo as _module

if TYPE_CHECKING:
    from slam_lab.pseudo import *  # noqa: F403

sys.modules[__name__] = _module
