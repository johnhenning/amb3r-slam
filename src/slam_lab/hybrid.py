"""Sparse native tracking around a SLAM system indexed by learned keyframes."""

import ctypes as ct
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .contracts import Array, RunStatistics
from .runtime import SlamSystem
from .types import Frame


class NativeTracker:
    def __init__(self, library: Path) -> None:
        self.track = ct.CDLL(str(library.resolve())).track_rgb
        ptr = np.ctypeslib.ndpointer
        rgb = ptr(np.uint8, ndim=3, flags="C_CONTIGUOUS")
        matrix = ptr(np.float64, ndim=2, flags="C_CONTIGUOUS")
        self.track.argtypes = [
            rgb,
            rgb,
            ct.c_int,
            ct.c_int,
            ptr(np.float32, ndim=2, flags="C_CONTIGUOUS"),
            ct.c_int,
            ct.c_int,
            matrix,
            matrix,
        ]
        self.track.restype = ct.c_int

    def __call__(self, key: Array, image: Array, depth: Array, k: Array) -> Array | None:
        if (
            image.ndim != 3
            or image.shape[2] != 3
            or key.shape != image.shape
            or depth.ndim != 2
            or k.shape != (3, 3)
            or not image.size
            or not depth.size
        ):
            raise ValueError("Invalid RGB, depth or calibration shape")
        pose = np.eye(4)
        n = self.track(
            np.ascontiguousarray(key),
            np.ascontiguousarray(image),
            *image.shape[:2],
            np.ascontiguousarray(depth, np.float32),
            *depth.shape,
            np.ascontiguousarray(k, np.float64),
            pose,
        )
        if n < 0:
            raise RuntimeError("Native tracking failed")
        return pose if n else None


class Hybrid:
    """The caller owns the core context. Only learned keys enter its mapping queue."""

    def __init__(
        self,
        core: SlamSystem,
        interval: int,
        track: Callable[[Array, Array, Array, Array], Array | None],
    ) -> None:
        if interval < 2 or core.count or core.config.metric or core.config.lidar:
            raise ValueError("Hybrid requires a fresh monocular system and interval >= 2")
        self.core = core
        core.frontend.capture_geometry = True
        core.store.compress = False
        self.track = track
        self.interval = interval
        self.keys: list[int] = []
        self.offsets: list[tuple[int, Array]] = []
        self.timestamps: list[float] = []
        self.online_poses: list[Array] = []
        self.latencies: list[float] = []
        self.fallbacks = 0
        self.key: Frame | None = None

    @property
    def count(self) -> int:
        return len(self.timestamps)

    def push(self, frame: Frame) -> Array:
        start = time.perf_counter()
        if (
            self.core.closed
            or frame.index != self.count
            or not np.isfinite(frame.timestamp)
            or (self.timestamps and frame.timestamp <= self.timestamps[-1])
        ):
            raise ValueError("Invalid hybrid stream")
        relative = None
        if self.key is not None and frame.index - self.key.index < self.interval:
            depth, k = self.core.frontend.last_geometry
            relative = self.track(self.key.rgb, frame.rgb, depth, k)
            if relative is None:
                self.fallbacks += 1
        if relative is None:
            result = self.core.push(Frame(len(self.keys), frame.timestamp, frame.rgb))
            self.keys.append(frame.index)
            self.key = frame
            relative = np.eye(4)
            pose = result.pose
        else:
            pose = self.core.online_poses[-1] @ relative
        self.offsets.append((len(self.keys) - 1, relative))
        self.timestamps.append(frame.timestamp)
        self.online_poses.append(pose.copy())
        self.latencies.append((time.perf_counter() - start) * 1000)
        return pose

    def trajectory(self) -> Array:
        keys = self.core.trajectory()
        return np.stack([keys[i] @ offset for i, offset in self.offsets])

    def statistics(self) -> RunStatistics:
        stats = self.core.statistics()
        stats.update(
            frames=self.count,
            keyframes=len(self.keys),
            sparse_failures=self.fallbacks,
            keyframe_interval=self.interval,
            push_latency_ms_p50=float(np.median(self.latencies)),
            push_latency_ms_p95=float(np.percentile(self.latencies, 95)),
            push_throughput_fps=1000 / float(np.mean(self.latencies)),
        )
        return stats
