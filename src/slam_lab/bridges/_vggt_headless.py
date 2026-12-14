"""Executed by the separate VGGT Python interpreter, from its checkout."""

import importlib
import os
import random
import runpy
import sys
from pathlib import Path


def main() -> None:
    if "SLAM_VGGT_SEED" in os.environ:
        import numpy as np
        import torch

        seed = int(os.environ["SLAM_VGGT_SEED"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    sys.path.insert(0, str(Path.cwd()))
    solver = importlib.import_module("vggt_slam.solver")
    # Pinned main.py always opens a Viser server and draws the final map.
    # Leave the inference, optimization, keyframe and export paths intact.
    setattr(solver, "Viewer", object)
    solver.Solver.update_all_submap_vis = lambda self: None
    runpy.run_path("main.py", run_name="__main__")


if __name__ == "__main__":
    main()
