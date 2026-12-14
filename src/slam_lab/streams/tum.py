"""Registered TUM Freiburg 1 RGB-D stream for calibrated sensor replay."""

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from ..contracts import Array, JsonObject
from ..evaluation import associate, read_tum
from ..rgbd_gaps import depth_outages
from ..sensors import RGBD, Calibration, Packet, Rig
from .datasets import _list_file

_PAIR_TOLERANCE_MS = 20
_UNITS_PER_METER = 5000


class TumRGBD:
    """Associate RGB and depth once, then decode selected pairs on each replay.

    Outage cycles count all paired frames before stride and frame limits.
    Coverage can use rgb_times (seconds), paired_indices into that timeline,
    and the corresponding outages mask. Reference poses are evaluator-only.
    """

    def __init__(
        self,
        directory: Path,
        *,
        max_frames: int | None = None,
        stride: int = 1,
        drop_depth: int = 0,
        period: int = 30,
    ) -> None:
        if not directory.name.startswith("rgbd_dataset_freiburg1_"):
            raise ValueError("Expected a Freiburg 1 directory")
        if type(stride) is not int or stride < 1:
            raise ValueError("Expected positive integer stride")
        if max_frames is not None and (type(max_frames) is not int or max_frames < 1):
            raise ValueError("Expected positive integer max_frames")
        if type(drop_depth) is not int or type(period) is not int:
            raise ValueError("Expected integer depth outage parameters")

        self._root = directory
        self._images = _list_file(directory / "rgb.txt")
        self._depths = _list_file(directory / "depth.txt")
        times = np.array([t for t, _ in self._images])
        depth_times = np.array([t for t, _ in self._depths])
        for stamps in (times, depth_times):
            if not np.isfinite(stamps).all() or (np.diff(stamps) <= 0).any():
                raise ValueError("Expected finite increasing timestamps")
        ids, dids = associate(times, depth_times, _PAIR_TOLERANCE_MS / 1000)
        self.rgb_times = np.array([round(t * 1e9) / 1e9 for t, _ in self._images])
        self.paired_indices = ids[::stride][:max_frames]
        self._depth_indices = dids[::stride][:max_frames]
        self.outages = depth_outages(len(ids), drop_depth, period)[::stride][:max_frames]
        k = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
        self.rig: Rig = {"camera": Calibration("rgbd", np.eye(4), "tum", 0, k, (640, 480))}
        self.config: JsonObject = {
            "source_rgb": len(self._images),
            "drop_depth": drop_depth,
            "period": period,
            "source_depth": len(self._depths),
            "pair_tolerance_ms": _PAIR_TOLERANCE_MS,
            "units_per_meter": _UNITS_PER_METER,
        }
        if stride != 1 or max_frames is not None:
            self.config.update(sampling_stride=stride, max_frames=max_frames)

    def packets(self) -> Iterator[Packet]:
        """Yield RGB-stamped camera packets with separate depth acquisition times."""
        for i, j, drop in zip(self.paired_indices, self._depth_indices, self.outages, strict=True):
            t, image = self._images[i]
            dt, depth = self._depths[j]
            rgb = cv2.imread(str(self._root / image), cv2.IMREAD_COLOR)
            z = cv2.imread(str(self._root / depth), cv2.IMREAD_UNCHANGED)
            if rgb is None or z is None or z.dtype != np.uint16 or z.ndim != 2:
                raise ValueError("Invalid TUM RGB or depth PNG")
            if drop:
                z.fill(0)
            yield Packet(
                "camera",
                round(t * 1e9),
                RGBD(
                    cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB),
                    z.astype(np.float32) / _UNITS_PER_METER,
                    round(dt * 1e9),
                ),
            )

    def reference(self) -> tuple[Array, Array]:
        """Read the full reference trajectory only on explicit evaluator request."""
        return read_tum(self._root / "groundtruth.txt")
