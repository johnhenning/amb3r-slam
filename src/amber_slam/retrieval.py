"""Compatibility alias for slam_lab.retrieval."""

import sys
from typing import TYPE_CHECKING

from slam_lab import retrieval as _module

if TYPE_CHECKING:
    from slam_lab.retrieval import *  # noqa: F403

sys.modules[__name__] = _module
