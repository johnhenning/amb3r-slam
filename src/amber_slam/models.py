"""Compatibility alias for slam_lab.models."""

import sys
from typing import TYPE_CHECKING

from slam_lab import models as _module

if TYPE_CHECKING:
    from slam_lab.models import *  # noqa: F403

sys.modules[__name__] = _module
