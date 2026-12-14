"""Compose TUM replay with explicit, per-trial dependencies."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np
from PIL import Image

from .contracts import Array, RunStatistics
from .diagnostics.profiling import ReplayProfiler
from .runtime import SlamSystem
from .streams.ingress import pipe_rgb
from .tracking.hybrid import AsyncHybrid, FlowChain, Hybrid, NativeTracker
from .types import Frame


class PoseStream(Protocol):
    timestamps: list[float]
    latencies: list[float]
    online_poses: list[Array]

    @property
    def count(self) -> int: ...
    def push(self, frame: Frame) -> object: ...
    def trajectory(self) -> Array: ...
    def statistics(self) -> RunStatistics: ...


@dataclass(frozen=True)
class Session:
    stream: PoseStream
    drain: Callable[[], None] = lambda: None
    save: Callable[[Path], None] = lambda output: None


@dataclass(frozen=True)
class Tracking:
    name: str
    open: Callable[[SlamSystem, ReplayProfiler, ExitStack], Session]


class Event(NamedTuple):
    task: int
    index: int
    release_ns: int
    deadline_ns: int
    start_ns: int
    finish_ns: int
    dropped: bool
    missed: bool
    overrun: bool


Dispatch = Callable[[Sequence[int], Callable[[int], None]], Sequence[Event]]
Consume = Callable[[int, Array, float], None]
Delivery = Callable[
    [Sequence[Path], Sequence[int], Dispatch, Consume, float],
    tuple[Sequence[Event], dict[str, int]],
]


@dataclass(frozen=True)
class Release:
    name: str
    bind: Callable[[float], Dispatch]
    paced: bool = True


@dataclass(frozen=True)
class Ingress:
    name: str
    deliver: Delivery
    annotate: Callable[[RunStatistics], None] = lambda stats: None


def _immediate(offsets: Sequence[int], process: Callable[[int], None]) -> Sequence[Event]:
    for i in range(len(offsets)):
        process(i)
    return ()


def _python(origin: float) -> Dispatch:
    def replay(offsets: Sequence[int], process: Callable[[int], None]) -> Sequence[Event]:
        for i, ns in enumerate(offsets):
            while (remaining := ns * 1e-9 - (time.perf_counter() - origin)) > 0:
                time.sleep(remaining)
            process(i)
        return ()

    return replay


def _inline(
    paths: Sequence[Path],
    offsets: Sequence[int],
    dispatch: Dispatch,
    consume: Consume,
    origin: float,
) -> tuple[Sequence[Event], dict[str, int]]:
    def decode(i: int) -> None:
        start = time.perf_counter()
        with Image.open(paths[i]) as image:
            rgb = np.array(image.convert("RGB"))
        consume(i, rgb, start)

    return dispatch(offsets, decode), {}


def _rust(
    paths: Sequence[Path],
    offsets: Sequence[int],
    dispatch: Dispatch,
    consume: Consume,
    origin: float,
) -> tuple[Sequence[Event], dict[str, int]]:
    return pipe_rgb(
        paths, offsets, dispatch, lambda i, rgb: consume(i, rgb, time.perf_counter()), origin
    )


IMMEDIATE = Release("immediate", lambda origin: _immediate, paced=False)
PYTHON = Release("python", _python)
INLINE = Ingress("inline", _inline)
RUST = Ingress("rust", _rust, lambda stats: stats.update(rust_rgb=True))
DENSE = Tracking("dense", lambda system, profile, stack: Session(system))


def native_release() -> Release:
    replay = import_module("robotics_runtime").replay

    def dispatch(offsets: Sequence[int], callback: Callable[[int], None]) -> Sequence[Event]:
        events = replay(offsets, callback)
        if len(events) != len(offsets):
            raise RuntimeError("Incomplete native scheduler trace")
        return events

    return Release("native", lambda origin: dispatch)


def _keys(stream: Hybrid, output: Path) -> None:
    (output / "keyframes.json").write_text(json.dumps(stream.keys))


def sparse(tracker: NativeTracker, interval: int) -> Tracking:
    def start(system: SlamSystem, profile: ReplayProfiler, stack: ExitStack) -> Session:
        stream = Hybrid(system, interval, profile.wrap("sparse.pnp", tracker))
        return Session(stream, stream.drain, lambda out: _keys(stream, out))

    return Tracking("sparse", start)


def overlap(tracker: NativeTracker, interval: int) -> Tracking:
    def start(system: SlamSystem, profile: ReplayProfiler, stack: ExitStack) -> Session:
        pool = stack.enter_context(ThreadPoolExecutor(1))
        stream = Hybrid(system, interval, profile.wrap("sparse.pnp", tracker), pool)
        return Session(stream, stream.drain, lambda out: _keys(stream, out))

    return Tracking("overlap", start)


def flow(tracker: NativeTracker, interval: int) -> Tracking:
    def start(system: SlamSystem, profile: ReplayProfiler, stack: ExitStack) -> Session:
        pool = stack.enter_context(ThreadPoolExecutor(1))

        def chain(rgb: Array, depth: Array, k: Array) -> Callable[[Array], Array | None]:
            return profile.wrap("sparse.flow", FlowChain(tracker, rgb, depth, k))

        stream = AsyncHybrid(system, interval, profile.wrap("sparse.pnp", tracker), pool, chain)

        def save(output: Path) -> None:
            _keys(stream, output)
            with (output / "learned_waits.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("frame", "reason", "wait_ms"))
                writer.writerows(stream.waits)

        return Session(stream, stream.drain, save)

    return Tracking("flow", start)


@dataclass(frozen=True)
class Pipeline:
    tracking: Tracking = DENSE
    release: Release = IMMEDIATE
    ingress: Ingress = INLINE

    def components(self) -> dict[str, str]:
        return dict(
            tracking=self.tracking.name, release=self.release.name, ingress=self.ingress.name
        )


@dataclass(frozen=True)
class Preset:
    tracker: Callable[[NativeTracker, int], Tracking] | None = None
    release: Callable[[], Release] = lambda: IMMEDIATE
    ingress: Ingress = INLINE

    def build(self, tracker: NativeTracker | None = None, interval: int = 16) -> Pipeline:
        if self.tracker is None:
            if tracker is not None or interval != 16:
                raise ValueError("Dense pipeline does not use a native tracker")
            tracking = DENSE
        else:
            if tracker is None or interval < 2:
                raise ValueError("Choose --native-tracker and an interval >= 2")
            tracking = self.tracker(tracker, interval)
        return Pipeline(tracking, self.release(), self.ingress)


PRESETS = {
    "dense": Preset(),
    "paced": Preset(release=lambda: PYTHON),
    "sparse": Preset(sparse),
    "overlap": Preset(overlap),
    "native-overlap": Preset(overlap, native_release),
    "native-flow": Preset(flow, native_release),
    "native-flow-rust": Preset(flow, native_release, RUST),
}


def resolve(
    pipeline: Pipeline | None,
    tracker: NativeTracker | None,
    interval: int,
    *,
    paced: bool,
    native_schedule: bool,
    overlap_keys: bool,
    async_flow: bool,
    rust_rgb: bool,
) -> Pipeline:
    """Compatibility boundary for existing callers. Never override an explicit dependency."""
    if pipeline is not None:
        if (
            tracker is not None
            or interval != 16
            or any((paced, native_schedule, overlap_keys, async_flow, rust_rgb))
        ):
            raise ValueError("Cannot mix an injected pipeline and legacy replay options")
        return pipeline
    if rust_rgb and not native_schedule:
        raise ValueError("Rust RGB requires the native release scheduler")
    if native_schedule and not paced:
        raise ValueError("Native release scheduling requires paced replay")
    if async_flow and (tracker is None or not overlap_keys):
        raise ValueError("Async flow requires native tracking and key overlap")
    if overlap_keys and tracker is None:
        raise ValueError("Key overlap requires a native tracker")
    factory = flow if async_flow else overlap if overlap_keys else sparse
    tracking = DENSE if tracker is None else factory(tracker, interval)
    release = native_release() if native_schedule else PYTHON if paced else IMMEDIATE
    return Pipeline(tracking, release, RUST if rust_rgb else INLINE)
