"""Compatibility alias for slam_lab.datasets."""

import sys
from typing import TYPE_CHECKING

from slam_lab import datasets as _module

if TYPE_CHECKING:
    from slam_lab.datasets import *  # noqa: F403

sys.modules[__name__] = _module
