import os
from pathlib import Path

import numpy as np
import pytest

from slam_lab.backend import SlamConfig
from slam_lab.contracts import Array
from slam_lab.runtime import SlamSystem, TrackingResult
from slam_lab.tracking.hybrid import Hybrid, NativeTracker
from slam_lab.types import Frame
from tests.support import OracleModel


@pytest.mark.parametrize("asynchronous", [False, True])
def test_sparse_stream(tmp_path: Path, asynchronous: bool) -> None:
    def sparse(a: Array, b: Array, d: Array, k: Array) -> Array | None:
        assert d.shape == (32, 32) and k.shape == (3, 3)
        if b[0, 0, 0] == 1:
            return None
        p = np.eye(4)
        p[0, 3] = 0.01
        return p

    with SlamSystem(
        OracleModel(), OracleModel(), tmp_path, SlamConfig(window=6, stride=1), asynchronous
    ) as core:
        stream = Hybrid(core, 2, sparse)
        for i in range(18):
            stream.push(Frame(i, i / 30, np.full((32, 32, 3), i, np.uint8)))
        with pytest.raises(ValueError):
            stream.push(Frame(18, 0, np.zeros((32, 32, 3), np.uint8)))
    assert stream.keys == [0, *range(1, 18, 2)]
    assert stream.statistics()["sparse_failures"] == 1
    poses = stream.trajectory()
    np.testing.assert_allclose(poses[stream.keys], core.trajectory())
    assert poses[2, 0, 3] == pytest.approx(poses[1, 0, 3] + 0.01)
    assert len(stream.online_poses) == 18


def test_native_translation() -> None:
    if not (library := os.getenv("SLAM_TRACKER")):
        pytest.skip("Set SLAM_TRACKER to the compiled OpenCV tracker")
    track = NativeTracker(Path(library))
    a = np.random.default_rng(0).integers(0, 256, (240, 320, 3), np.uint8)
    d = np.ones((120, 160), np.float32) * 2
    k = np.array([[100.0, 0, 79.5], [0, 100, 59.5], [0, 0, 1]])
    p = track(a, np.roll(a, 4, axis=1), d, k)
    assert p is not None
    np.testing.assert_allclose(p[:3, 3], [-0.04, 0, 0], atol=0.005)
    assert track(a * 0, a, d, k) is None
    with pytest.raises(ValueError):
        track(a, a[:20], d, k)


def test_overlapping_key_ownership(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    release = Event()
    with SlamSystem(OracleModel(), OracleModel(), tmp_path) as core, ThreadPoolExecutor(1) as pool:
        pool.submit(release.wait, 5)
        stream = Hybrid(core, 2, lambda *_: np.eye(4), pool)
        try:
            for i in range(4):
                stream.push(Frame(i, i / 30, np.zeros((32, 32, 3), np.uint8)))
            assert stream.keys == [0, 2]
            assert [i for i, _ in stream.offsets] == [0, 0, 1, 0]
        finally:
            release.set()
        stream.drain()
        assert core.count == 2
    np.testing.assert_allclose(stream.trajectory()[stream.keys], core.trajectory())


def test_overlapping_failure(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    with (
        pytest.raises(RuntimeError, match="failed key"),
        SlamSystem(OracleModel(), OracleModel(), tmp_path) as core,
        ThreadPoolExecutor(1) as pool,
    ):
        stream = Hybrid(core, 2, lambda *_: np.eye(4), pool)
        for i in range(2):
            stream.push(Frame(i, i / 30, np.zeros((32, 32, 3), np.uint8)))

        def fail(frame: Frame) -> TrackingResult:
            raise RuntimeError("failed key")

        core.push = fail
        stream.push(Frame(2, 2 / 30, np.zeros((32, 32, 3), np.uint8)))
        stream.drain()


def test_native_flow_keeps_depth_anchor() -> None:
    from slam_lab.tracking.hybrid import FlowChain

    if not (library := os.getenv("SLAM_TRACKER")):
        pytest.skip("Set SLAM_TRACKER to the compiled OpenCV tracker")
    a = np.random.default_rng(23).integers(0, 256, (240, 320, 3), np.uint8)
    k = np.array([[100.0, 0, 79.5], [0, 100.0, 59.5], [0, 0, 1]])
    chain = FlowChain(NativeTracker(Path(library)), a, np.full((120, 160), 2.0), k)
    for shift in (4, 8, 12):
        p = chain(np.roll(a, shift, axis=1))
        assert p is not None
        np.testing.assert_allclose(p[:3, 3], [-0.01 * shift, 0, 0], atol=0.008)
        state = chain.points.copy()
        assert chain(a * 0) is None
        np.testing.assert_array_equal(chain.points, state)
    with pytest.raises(ValueError):
        chain(a[:100])


def _frame(i: int) -> Frame:
    return Frame(i, i / 30, np.full((32, 32, 3), i, np.uint8))


@pytest.mark.parametrize("asynchronous", [False, True])
def test_async_no_routine_wait(tmp_path: Path, asynchronous: bool) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from slam_lab.tracking.hybrid import AsyncHybrid

    gate = Event()
    with (
        SlamSystem(
            OracleModel(), OracleModel(), tmp_path, SlamConfig(window=6, stride=1), asynchronous
        ) as core,
        ThreadPoolExecutor(1) as pool,
    ):
        stream = AsyncHybrid(core, 2, lambda *_: None, pool, lambda *_: lambda rgb: np.eye(4))
        stream.push(_frame(0))
        pool.submit(gate.wait, 5)
        try:
            for i in range(1, 6):
                stream.push(_frame(i))
            assert stream.keys == [0, 2]
            assert stream.deferred == 2
            assert [i for i, _ in stream.offsets] == [0, 0, 1, 0, 0, 0]
            assert stream.pending is not None and not stream.pending.done()
        finally:
            gate.set()
        stream.pending.result(5)
        stream.push(_frame(6))
        assert stream.owner == 1
        stream.drain()
        stream.drain()
        assert core.count == 3
        assert [r for _, r, _ in stream.waits] == ["init", "drain"]
        with pytest.raises(ValueError):
            stream.push(_frame(6))
    np.testing.assert_allclose(stream.trajectory()[stream.keys], core.trajectory())


def test_reject_and_recover(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from slam_lab.tracking.hybrid import AsyncHybrid

    with SlamSystem(OracleModel(), OracleModel(), tmp_path) as core, ThreadPoolExecutor(1) as pool:
        stream = AsyncHybrid(
            core,
            2,
            lambda *_: None,
            pool,
            lambda key, *_: (
                lambda rgb: None if key[0, 0, 0] == 2 or rgb[0, 0, 0] == 4 else np.eye(4)
            ),
        )
        for i in range(3):
            stream.push(_frame(i))
        assert stream.pending is not None
        stream.pending.result(5)
        stream.push(_frame(3))
        assert stream.rejected == 1 and stream.owner == 0
        stream.push(_frame(4))
        assert stream.fallbacks == 1 and stream.owner == 2
        assert stream.waits[-1][:2] == (4, "recovery")

        def fail(frame: Frame) -> TrackingResult:
            raise RuntimeError("recovery worker failed")

        core.push = fail
        stream.push(_frame(5))
        stream.push(_frame(6))
        with pytest.raises(RuntimeError, match="recovery worker failed"):
            stream.drain()


@pytest.mark.parametrize("provider", ["overlap", "flow"])
def test_injected_native_session(tmp_path: Path, provider: str) -> None:
    from contextlib import ExitStack

    from slam_lab import pipeline
    from slam_lab.diagnostics.profiling import ReplayProfiler

    if not (library := os.getenv("SLAM_TRACKER")):
        pytest.skip("Set SLAM_TRACKER to the compiled OpenCV tracker")
    tracker = NativeTracker(Path(library))
    factory = {"overlap": pipeline.overlap, "flow": pipeline.flow}[provider]
    with (
        ReplayProfiler(tmp_path / "profile") as profile,
        SlamSystem(OracleModel(), OracleModel(), tmp_path / "system") as core,
        ExitStack() as stack,
    ):
        session = factory(tracker, 2).open(core, profile, stack)
        for i in range(5):
            session.stream.push(_frame(i))
        session.drain()
    session.save(tmp_path)
    assert (tmp_path / "keyframes.json").is_file()
    assert (tmp_path / "learned_waits.csv").is_file() == (provider == "flow")
    assert len(session.stream.trajectory()) == 5
