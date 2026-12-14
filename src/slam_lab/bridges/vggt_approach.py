"""Experimental offline adapter for the upstream VGGT-SLAM 2.0 CLI."""

import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ..benchmark import sha256_file
from ..contracts import JsonObject
from ..experiments import Trajectory
from ..types import Frame
from .external import run_child, verify_checkout

SPARK_REVISION = "13b2c09d36e2d47b7d61f37dd0d61252e6b80aae"
CPU_SHA256 = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
UPSTREAM_REVISION = "35327ac28b7d193df9ccc39ba6346052bb6f1207"


def parse_poses(path: Path, timestamps: list[float]) -> Trajectory:
    """Map integer image IDs back to exact original timestamps.

    Overlapping submaps can repeat IDs; retain the last exported estimate.
    """
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Invalid original timestamps")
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


def read_diagnostics(log: Path) -> JsonObject:
    """Separate retrieval candidates from closures counted in the final graph."""
    result: JsonObject = {}
    candidates = rejected = 0
    with log.open(errors="replace") as stream:
        for raw in stream:
            line = re.sub(r"\x1b\[[0-9;]*m", "", raw).strip()
            if match := re.fullmatch(r"Total number of (submaps|loop closures) in map (\d+)", line):
                result[match[1].replace(" ", "_")] = int(match[2])
            elif match := re.fullmatch(r"(\d+) frames processed", line):
                result["keyframes"] = int(match[1])
            elif line.startswith("detected_loops [LoopMatch("):
                # The pinned CLI supports at most one candidate per submap.
                candidates += 1
            elif line == "Loop closure image match ratio too low, skipping loop closure":
                rejected += 1
    if candidates or rejected:
        result.update(retrieval_candidates=candidates, rejected_by_match_ratio=rejected)
    return result


class VggtReplayApproach:
    """Spool lossless RGB frames; run upstream in its separate Python environment."""

    execution_mode = "offline-subprocess"
    revision = UPSTREAM_REVISION

    def __init__(
        self,
        output: Path,
        checkout: Path,
        python: Path,
        *,
        cpu_checkpoint: Path | None = None,
        spark_checkout: Path | None = None,
        timeout: float = 3600,
        submap_size: int = 16,
        max_loops: int = 1,
        min_disparity: float = 50,
        png_compression: int = 6,
    ) -> None:
        self.output = output.resolve()
        self.checkout = checkout.resolve(strict=True)
        # Resolving a venv Python symlink bypasses the installed environment.
        self.python = python.absolute()
        if not self.python.is_file():
            raise FileNotFoundError(self.python)
        self.diagnostics: JsonObject = {}
        self.timeout = timeout
        self.png_compression = png_compression
        if (
            not np.isfinite([timeout, min_disparity]).all()
            or timeout <= 0
            or not 0 <= png_compression <= 9
            or submap_size < 2
            or max_loops not in (0, 1)
            or min_disparity < 0
        ):
            raise ValueError("Invalid VGGT replay configuration")
        verify_checkout(self.checkout, self.revision)
        self.launcher = "_vggt_headless.py"
        self.extra: list[str] = []
        if cpu_checkpoint is not None or spark_checkout is not None:
            if cpu_checkpoint is None or spark_checkout is None or max_loops != 0:
                raise ValueError("CPU replay requires both paths and max_loops=0")
            verify_checkout(spark_checkout, SPARK_REVISION)
            if sha256_file(cpu_checkpoint) != CPU_SHA256:
                raise ValueError("Unexpected VGGT-1B checkpoint")
            self.launcher = "_vggt_cpu.py"
            self.extra = [
                "--checkpoint",
                str(cpu_checkpoint.resolve()),
                "--spark",
                str(spark_checkout.resolve()),
            ]
            self.diagnostics.update(
                {
                    "spark_revision": SPARK_REVISION,
                    "checkpoint_sha256": CPU_SHA256,
                    "device": "cpu-bf16",
                }
            )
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
        if frame.rgb.dtype != np.uint8 or frame.rgb.ndim != 3 or frame.rgb.shape[-1] != 3:
            raise ValueError("Expected uint8 RGB")
        Image.fromarray(frame.rgb).save(
            self.images / f"{frame.index:09d}.png", compress_level=self.png_compression
        )
        self.timestamps.append(frame.timestamp)

    def finish(self) -> Trajectory:
        if self.closed or self.finished:
            raise RuntimeError("VGGT replay already finished or closed")
        self.finished = True
        if len(self.timestamps) < 3:
            raise ValueError("Need at least three input frames")
        poses = self.output / "poses.txt"
        if poses.exists():
            raise FileExistsError(poses)
        log = self.output / "upstream.log"
        run_child(
            [
                str(self.python),
                "-P",
                str(Path(__file__).with_name(self.launcher).absolute()),
                "--image_folder",
                str(self.images),
                "--log_results",
                "--skip_dense_log",
                "--log_path",
                str(poses),
                *self.options,
                *self.extra,
            ],
            self.checkout,
            log,
            self.timeout,
        )
        self.diagnostics.update(read_diagnostics(log))
        return parse_poses(poses, self.timestamps)

    def close(self) -> None:
        self.closed = True


def create(output: Path, config: JsonObject) -> VggtReplayApproach:
    """Trusted factory; paths point to a separately installed upstream checkout."""
    return VggtReplayApproach(
        output,
        Path(str(config["checkout"])),
        Path(str(config["python"])),
        cpu_checkpoint=Path(str(config["cpu_checkpoint"])) if "cpu_checkpoint" in config else None,
        spark_checkout=Path(str(config["spark_checkout"])) if "spark_checkout" in config else None,
        timeout=float(str(config.get("timeout", 3600))),
        png_compression=int(str(config.get("png_compression", 6))),
        submap_size=int(str(config.get("submap_size", 16))),
        max_loops=int(str(config.get("max_loops", 1))),
        min_disparity=float(str(config.get("min_disparity", 50))),
    )
