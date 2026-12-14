import numpy as np
import pytest

from slam_lab.rgbd import RGBDOdometry
from slam_lab.sensors import RGBD, Calibration, Packet

K = np.array([[200.0, 0, 120], [0, 200, 80], [0, 0, 1]])
RIG = {"camera": Calibration("rgbd", np.eye(4), "sensor", 100, K, (240, 160))}
TEXTURE = np.random.default_rng(12).integers(0, 256, (160, 240, 3), dtype=np.uint8)
DEPTH = np.full((160, 240), 2, dtype=np.float32)


def pair(i: int, shift: int, depth: np.ndarray = DEPTH) -> Packet:
    t = i * 33_000_000
    return Packet("camera", t, RGBD(np.roll(TEXTURE, shift, axis=1), depth, t + 1_000_000))


def test_metric_motion_loss_and_recovery() -> None:
    tracker = RGBDOdometry(RIG)
    tracker.push(pair(0, 0))
    tracker.push(pair(1, 3))
    tracker.push(pair(2, 4, np.zeros_like(DEPTH)))
    tracker.push(pair(3, 6))
    trajectory = tracker.finish()
    stamps = (np.arange(4) * 33_000_000 + 100) / 1e9
    trajectory.validate(stamps)
    np.testing.assert_array_equal(trajectory.timestamps, stamps[[0, 1, 3]])
    np.testing.assert_allclose(
        trajectory.poses[:, :3, 3], [[0, 0, 0], [-0.03, 0, 0], [-0.06, 0, 0]], atol=0.002
    )
    tracker.close()
    tracker.close()
    with pytest.raises(RuntimeError):
        tracker.push(pair(4, 8))


def test_packet_and_clock_contracts() -> None:
    with pytest.raises(ValueError):
        RGBDOdometry({"image": Calibration("rgb", np.eye(4), "sensor", 0, K, (240, 160))})
    tracker = RGBDOdometry(RIG)
    for invalid in (DEPTH.astype(np.uint16), DEPTH[:20], DEPTH * np.nan, -DEPTH):
        with pytest.raises(ValueError):
            tracker.push(pair(0, 0, invalid))
    with pytest.raises(ValueError, match="skew"):
        tracker.push(Packet("camera", 0, RGBD(TEXTURE, DEPTH, 20_000_001)))
    tracker.push(pair(0, 0))
    with pytest.raises(ValueError, match="Unordered"):
        tracker.push(pair(0, 0))


def test_no_texture_and_inconsistent_depth() -> None:
    tracker = RGBDOdometry(RIG)
    tracker.push(Packet("camera", 0, RGBD(np.zeros_like(TEXTURE), DEPTH, 0)))
    tracker.push(pair(1, 0))
    noisy = np.random.default_rng(5).uniform(0.5, 4, DEPTH.shape)
    tracker.push(pair(2, 3, noisy))
    np.testing.assert_array_equal(tracker.finish().timestamps, [(33_000_000 + 100) / 1e9])
