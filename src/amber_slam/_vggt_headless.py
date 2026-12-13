"""Compatibility alias for slam_lab._vggt_headless."""

import sys
from typing import TYPE_CHECKING

from slam_lab import _vggt_headless as _module

if TYPE_CHECKING:
    from slam_lab._vggt_headless import *  # noqa: F403

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
