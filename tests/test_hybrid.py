import os
from pathlib import Path

import numpy as np
import pytest
from test_pipeline import OracleModel

from slam_lab.backend import SlamConfig
from slam_lab.contracts import Array
from slam_lab.hybrid import Hybrid, NativeTracker
from slam_lab.runtime import SlamSystem
from slam_lab.types import Frame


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
