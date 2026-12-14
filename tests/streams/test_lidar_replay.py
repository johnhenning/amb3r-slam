from pathlib import Path

import numpy as np
import pytest

from slam_lab.diagnostics.association import association_scores, landmark_scores
from slam_lab.lidar_replay import deskew, read_body_trajectory
from slam_lab.sensors import Calibration, Lidar


def test_lidar_exports(tmp_path: Path) -> None:
    path = tmp_path / "poses"
    rows = np.zeros((3, 26))
    rows[:, 0] = np.arange(3)
    rows[:, 7] = 1
    rows[:, 1] = [1, 2, 3]
    np.savetxt(path, rows)
    a = read_body_trajectory(path, "voxel-slam")
    path.write_text(
        "timestamp, x, y, z, r0, r1, r2\n"
        + "".join(f"{i * 10**9}, {i + 1}, 0, 0, 0, 0, 0\n" for i in range(3))
    )
    b = read_body_trajectory(path, "2fast2lamaa")
    np.testing.assert_array_equal(a.timestamps, b.timestamps)
    np.testing.assert_allclose(a.poses, b.poses)
    with pytest.raises(ValueError):
        read_body_trajectory(path, "voxel-slam")


def test_lidar_deskew() -> None:
    ext = np.eye(4)
    ext[0, 3] = 1
    rig = Calibration("lidar", ext, "lidar", 0)
    knots = np.stack([np.eye(4), np.diag([-1.0, -1.0, 1.0, 1.0])])
    knots[1, 0, 3] = 2
    scan = Lidar(np.array([[3.0, 0, 0], [-1, -3, 0], [-3.0, 0, 0]]), np.array([0, 5, 10]))
    np.testing.assert_allclose(
        deskew(scan, rig, np.array([0, 10]), knots), [[3.0, 0, 0]] * 3, atol=1e-8
    )
    with pytest.raises(ValueError):
        deskew(scan, rig, np.array([0, 9]), knots)


def test_object_association() -> None:
    s = association_scores([1, 1, 2, 2], [7, 7, 7, None])
    assert s["pair_recall"] == 0.5 and s["pair_precision"] == pytest.approx(1 / 3)
    m = landmark_scores(np.array([[1, 0, 0], [2, 0, 0]]), np.array([[2.0, 0, 0], [15, 0, 0]]), 0.5)
    assert m == {"matches": 1, "missed": 1, "spurious": 1, "rmse_m": 0.0}
