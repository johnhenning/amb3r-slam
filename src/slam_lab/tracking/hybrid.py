"""Sparse native tracking around a SLAM system indexed by learned keyframes."""

import ctypes as ct
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..contracts import Array, RunStatistics
from ..runtime import SlamSystem
from ..types import Frame


class NativeTracker:
    def __init__(self, library: Path) -> None:
        self.library = ct.CDLL(str(library.resolve()))
        self.track = self.library.track_rgb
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
        return self._solve(key, image, depth, k, self.track)

    def _solve(
        self,
        key: Array,
        image: Array,
        depth: Array,
        k: Array,
        solve: Callable[..., int],
        *state: object,
    ) -> Array | None:
        pose = np.eye(4)
        n = solve(
            np.ascontiguousarray(key),
            np.ascontiguousarray(image),
            *image.shape[:2],
            np.ascontiguousarray(depth, np.float32),
            *depth.shape,
            np.ascontiguousarray(k, np.float64),
            pose,
            *state,
        )
        if n < 0:
            raise RuntimeError("Native tracking failed")
        return pose if n else None


class FlowChain:
    """One learned anchor, one previous RGB and bounded native feature state."""

    def __init__(self, tracker: NativeTracker, key: Array, depth: Array, k: Array) -> None:
        self.tracker = tracker
        self.previous = key
        self.depth = depth
        self.k = k
        self.points = np.zeros((300, 4), np.float32)
        self.count = ct.c_int()
        self.solve = tracker.library.track_flow
        self.solve.argtypes = [
            *tracker.track.argtypes,
            np.ctypeslib.ndpointer(np.float32, shape=(300, 4), flags="C_CONTIGUOUS"),
            ct.POINTER(ct.c_int),
        ]
        self.solve.restype = ct.c_int

    def __call__(self, image: Array) -> Array | None:
        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.shape != self.previous.shape
            or not image.size
            or self.depth.ndim != 2
            or not self.depth.size
            or self.k.shape != (3, 3)
        ):
            raise ValueError("Invalid flow inputs")
        relative = self.tracker._solve(
            self.previous, image, self.depth, self.k, self.solve, self.points, ct.byref(self.count)
        )
        if relative is not None:
            self.previous = image
        return relative


class Hybrid:
    """The caller owns the core context. Only learned keys enter its mapping queue."""

    def __init__(
        self,
        core: SlamSystem,
        interval: int,
        track: Callable[[Array, Array, Array, Array], Array | None],
        worker: ThreadPoolExecutor | None = None,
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
        self.worker = worker
        self.pending: Future[tuple[Frame, Array, Array, Array]] | None = None
        self.active: tuple[Frame, Array, Array, Array] | None = None

    def _learn(self, index: int, frame: Frame) -> tuple[Frame, Array, Array, Array]:
        result = self.core.push(Frame(index, frame.timestamp, frame.rgb))
        return frame, result.pose, *self.core.frontend.last_geometry

    def drain(self) -> None:
        """Join the sole learned update before closing the core."""
        if self.pending is not None:
            self.active = self.pending.result()
            self.pending = None

    def _project(self, frame: Frame) -> Array | None:
        assert self.active is not None
        key, _, depth, k = self.active
        return self.track(key.rgb, frame.rgb, depth, k)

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
        if self.pending is not None and self.pending.done():
            self.drain()
        due = not self.keys or frame.index - self.keys[-1] >= self.interval
        if due:
            self.drain()
        relative = None
        if self.active is not None and (not due or self.worker is not None):
            relative = self._project(frame)
            if relative is None and self.pending is not None:
                # Retry with the fresher depth before promoting a new key.
                self.drain()
                relative = self._project(frame)
            if relative is None:
                self.fallbacks += 1
        if relative is None:
            self.active = self._learn(len(self.keys), frame)
            self.keys.append(frame.index)
            pose = self.active[1]
            self.offsets.append((len(self.keys) - 1, np.eye(4)))
        else:
            assert self.active is not None
            pose = self.active[1] @ relative
            if due:
                assert self.worker is not None
                self.pending = self.worker.submit(self._learn, len(self.keys), frame)
                self.keys.append(frame.index)
                self.offsets.append((len(self.keys) - 1, np.eye(4)))
            else:
                # Delayed geometry still references the previous key.
                owner = len(self.keys) - 1 - int(self.pending is not None)
                self.offsets.append((owner, relative))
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
            overlap_keys=self.worker is not None,
            push_latency_ms_p50=float(np.median(self.latencies)),
            push_latency_ms_p95=float(np.percentile(self.latencies, 95)),
            push_throughput_fps=1000 / float(np.mean(self.latencies)),
        )
        return stats


class AsyncHybrid(Hybrid):
    """Sparse front end and one serial owner of the learned SLAM core.

    The caller alone owns the flow chain, anchor index and pose history.
    Never block for a routine key. On actual tracking loss, wait for a
    pending measurement before resorting to learned recovery.
    """

    def __init__(
        self,
        core: SlamSystem,
        interval: int,
        track: Callable[[Array, Array, Array, Array], Array | None],
        worker: ThreadPoolExecutor,
        make_flow: Callable[[Array, Array, Array], Callable[[Array], Array | None]],
    ) -> None:
        super().__init__(core, interval, track, worker)
        self.make_flow = make_flow
        self.flow: Callable[[Array], Array | None] | None = None
        self.owner = -1
        self.deferred = 0
        self.rejected = 0
        self.waits: list[tuple[int, str, float]] = []

    def _submit(self, frame: Frame) -> None:
        assert self.pending is None and self.worker is not None
        self.pending = self.worker.submit(self._learn, len(self.keys), frame)
        self.keys.append(frame.index)

    def _take(self, index: int, reason: str) -> tuple[Frame, Array, Array, Array]:
        assert self.pending is not None
        start = time.perf_counter()
        result = self.pending.result()
        self.pending = None
        if reason:
            self.waits.append((index, reason, (time.perf_counter() - start) * 1000))
        return result

    def _try_candidate(self, frame: Frame, reason: str = "") -> Array | None:
        candidate = self._take(frame.index, reason)
        key, _, depth, k = candidate
        flow = self.make_flow(key.rgb, depth, k)
        relative = flow(frame.rgb)
        if relative is None:
            # The learned key still belongs to the backend. Its new feature
            # matches cannot displace working tracks without geometric support.
            self.rejected += 1
        else:
            self.flow = flow
            self.active = candidate
            self.owner = len(self.keys) - 1
        return relative

    def drain(self) -> None:
        if self.pending is not None:
            self._take(self.count, "drain")

    def push(self, frame: Frame) -> Array:
        start = time.perf_counter()
        if (
            self.core.closed
            or frame.index != self.count
            or not np.isfinite(frame.timestamp)
            or self.timestamps
            and frame.timestamp <= self.timestamps[-1]
        ):
            raise ValueError("Invalid hybrid stream")
        relative = None
        if self.pending is not None and self.pending.done():
            relative = self._try_candidate(frame)
        if relative is None and self.flow is not None:
            relative = self.flow(frame.rgb)
            if relative is None:
                # Re-detect on the active key if the chain has exhausted its points.
                relative = self._project(frame)
            if relative is None and self.pending is not None:
                relative = self._try_candidate(frame, "lost_wait")
        if relative is None:
            self.fallbacks += int(bool(self.keys))
            self._submit(frame)
            self.active = self._take(frame.index, "recovery" if self.count else "init")
            self.owner = len(self.keys) - 1
            _, pose, depth, k = self.active
            self.flow = self.make_flow(frame.rgb, depth, k)
            offset = (self.owner, np.eye(4))
        else:
            assert self.active is not None
            pose = self.active[1] @ relative
            offset = (self.owner, relative)
            if frame.index - self.keys[-1] >= self.interval:
                if self.pending is None:
                    self._submit(frame)
                    offset = (len(self.keys) - 1, np.eye(4))
                else:
                    self.deferred += 1
        self.offsets.append(offset)
        self.timestamps.append(frame.timestamp)
        self.online_poses.append(pose.copy())
        self.latencies.append((time.perf_counter() - start) * 1000)
        return pose

    def statistics(self) -> RunStatistics:
        stats = super().statistics()
        stats.update(
            async_flow=True,
            deferred_key_frames=self.deferred,
            rejected_flow_anchors=self.rejected,
            recovery_wait_ms=sum(t for _, r, t in self.waits if r in ("lost_wait", "recovery")),
        )
        return stats
