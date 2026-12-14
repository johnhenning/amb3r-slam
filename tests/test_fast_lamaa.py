import os
import sys
from pathlib import Path

import numpy as np
import pytest

from slam_lab.bridges.fast_lamaa import FastLamaa
from slam_lab.sensors import Calibration, Imu, Lidar, Packet


def rig() -> dict[str, Calibration]:
    return {
        "imu": Calibration("imu", np.eye(4), "host", 0),
        "lidar": Calibration("lidar", np.eye(4), "host", 0),
    }


def test_ring_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("slam_lab.bridges.fast_lamaa.verify_checkout", lambda *_: None)
    method = FastLamaa(tmp_path / "replay", rig(), tmp_path, Path(sys.executable))
    for rings in (None, np.array([0, 1, -1])):
        with pytest.raises(ValueError):
            method.push(Packet("lidar", 100, Lidar(np.ones((3, 3)), np.arange(3), rings)))
    with pytest.raises(ValueError):
        method.finish()
    method.close()


@pytest.mark.dataset
def test_native_lamaa(tmp_path: Path) -> None:
    if not os.getenv("LAMAA_CHECKOUT") or not os.getenv("LAMAA_BINARY"):
        pytest.skip("Set LAMAA_CHECKOUT and LAMAA_BINARY for native LiDAR odometry")
    method = FastLamaa(
        tmp_path / "run",
        rig(),
        Path(os.environ["LAMAA_CHECKOUT"]),
        Path(os.environ["LAMAA_BINARY"]),
        timeout=30,
    )
    # Sample a static six-plane room with a spinning 16-channel LiDAR.
    azimuth, elevation = np.meshgrid(
        np.arange(720) * np.pi / 360, np.linspace(-0.35, 0.35, 16), indexing="ij"
    )
    rays = np.column_stack(
        [np.cos(azimuth.ravel()), np.sin(azimuth.ravel()), np.tan(elevation.ravel())]
    )
    xyz = rays / np.max(np.abs(rays) / [5.0, 4.0, 1.4], axis=1, keepdims=True)
    rings = np.tile(np.arange(16), 720)
    offsets = np.arange(len(xyz)) * 100_000_000 // len(xyz)
    for i in range(141):
        t = i * 5000000
        method.push(Packet("imu", t, Imu(np.zeros(3), np.array([0.0, 0.0, 9.8]))))
        if i in (20, 40, 60, 80, 100):
            method.push(Packet("lidar", t, Lidar(xyz, offsets, rings)))
    traj = method.finish()
    np.testing.assert_allclose(traj.timestamps, [0.1, 0.2, 0.3, 0.4, 0.5])
    np.testing.assert_allclose(traj.poses, np.repeat(np.eye(4)[None], 5, axis=0), atol=0.01)
