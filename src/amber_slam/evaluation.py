"""Compatibility alias for slam_lab.evaluation."""

import sys
from typing import TYPE_CHECKING

from slam_lab import evaluation as _module

if TYPE_CHECKING:
    from slam_lab.evaluation import *  # noqa: F403

sys.modules[__name__] = _module
