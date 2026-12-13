"""Experimental offline adapter for the upstream VGGT-SLAM 2.0 CLI."""

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .contracts import JsonObject
from .experiments import Trajectory
from .types import Frame

UPSTREAM_REVISION = "35327ac28b7d193df9ccc39ba6346052bb6f1207"


def parse_poses(path: Path, timestamps: list[float]) -> Trajectory:
    """Map integer image IDs back to exact original timestamps.

    Overlapping submaps can repeat IDs; retain the last exported estimate.
    """
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape[1] != 8 or not np.isfinite(rows).all():
        raise ValueError("Expected finite VGGT TUM rows with eight columns")
    poses: dict[int, np.ndarray] = {}
    for row in rows:
        index = int(row[0])
        if row[0] != index or not 0 <= index < len(timestamps):
            raise ValueError("Unknown VGGT image ID")
        if not np.isclose(np.linalg.norm(row[4:]), 1, atol=1e-5):
            raise ValueError("Invalid exported quaternion")
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(row[4:]).as_matrix()
        pose[:3, 3] = row[1:4]
        poses[index] = pose
    ids = sorted(poses)
    result = Trajectory(np.asarray([timestamps[i] for i in ids]), np.stack([poses[i] for i in ids]))
    result.validate(np.asarray(timestamps))
    return result


class VggtReplayApproach:
    """Spool lossless RGB frames; run upstream in its separate Python environment."""

    def __init__(
        self,
        output: Path,
        checkout: Path,
        python: Path,
        *,
        timeout: float = 3600,
        submap_size: int = 16,
        max_loops: int = 1,
        min_disparity: float = 50,
    ) -> None:
        self.output = output.resolve()
        self.checkout = checkout.resolve(strict=True)
        self.python = python.resolve(strict=True)
        self.timeout = timeout
        if timeout <= 0 or submap_size < 2 or max_loops not in (0, 1) or min_disparity < 0:
            raise ValueError("Invalid VGGT replay configuration")
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=self.checkout, text=True
        ).strip()
        if revision != UPSTREAM_REVISION:
            raise ValueError(f"Expected VGGT revision {UPSTREAM_REVISION}, got {revision}")
        if subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=self.checkout, text=True
        ).strip():
            raise ValueError("VGGT checkout has tracked modifications")
        self.images = self.output / "rgb"
        self.images.mkdir(parents=True, exist_ok=False)
        self.timestamps: list[float] = []
        self.closed = False
        self.finished = False
        self.options = [
            "--submap_size",
            str(submap_size),
            "--max_loops",
            str(max_loops),
            "--min_disparity",
            str(min_disparity),
        ]

    def push(self, frame: Frame) -> None:
        if self.closed or self.finished:
            raise RuntimeError("VGGT replay is no longer accepting frames")
        if frame.index != len(self.timestamps):
            raise ValueError("Expected contiguous frame indices")
        if not np.isfinite(frame.timestamp) or (
            self.timestamps and frame.timestamp <= self.timestamps[-1]
        ):
            raise ValueError("Expected strictly increasing timestamps")
        Image.fromarray(frame.rgb).save(self.images / f"{frame.index:09d}.png")
        self.timestamps.append(frame.timestamp)

    def finish(self) -> Trajectory:
        if self.closed or self.finished:
            raise RuntimeError("VGGT replay already finished or closed")
        self.finished = True
        if len(self.timestamps) < 3:
            raise ValueError("Need at least three input frames")
        poses = self.output / "poses.txt"
        with (self.output / "upstream.log").open("wb") as log:
            subprocess.run(
                [
                    str(self.python),
                    str(self.checkout / "main.py"),
                    "--image_folder",
                    str(self.images),
                    "--log_results",
                    "--skip_dense_log",
                    "--log_path",
                    str(poses),
                    *self.options,
                ],
                cwd=self.checkout,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                timeout=self.timeout,
                check=True,
            )
        return parse_poses(poses, self.timestamps)

    def close(self) -> None:
        self.closed = True


def create(output: Path, config: JsonObject) -> VggtReplayApproach:
    """Trusted factory; paths point to a separately installed upstream checkout."""
    return VggtReplayApproach(
        output,
        Path(str(config["checkout"])),
        Path(str(config["python"])),
        timeout=float(str(config.get("timeout", 3600))),
        submap_size=int(str(config.get("submap_size", 16))),
        max_loops=int(str(config.get("max_loops", 1))),
        min_disparity=float(str(config.get("min_disparity", 50))),
    )
