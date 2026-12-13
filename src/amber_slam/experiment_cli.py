"""Compatibility alias for slam_lab.experiment_cli."""

import sys
from typing import TYPE_CHECKING

from slam_lab import experiment_cli as _module

if TYPE_CHECKING:
    from slam_lab.experiment_cli import *  # noqa: F403

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
