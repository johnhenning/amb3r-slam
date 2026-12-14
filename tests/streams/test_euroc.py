import os
from pathlib import Path

import numpy as np
import pytest

from slam_lab.bridges.openvins import OpenVins
from slam_lab.sensor_experiment import run_sensors
from slam_lab.streams.euroc import Euroc


def test_euroc_reference_and_sync(tmp_path: Path) -> None:
    root = tmp_path / "mav0"
    for name in ("cam0", "cam1", "imu0", "state_groundtruth_estimate0"):
        (root / name).mkdir(parents=True)
    for i in range(2):
        t = np.eye(4)
        t[0, 3] = i + 1
        (root / f"cam{i}/sensor.yaml").write_text(f"""
T_BS: {{data: {t.flatten().tolist()}}}
camera_model: pinhole
intrinsics: [2,2,1,1]
distortion_model: radial-tangential
distortion_coefficients: [0,0,0,0]
resolution: [3,3]
""")
        (root / f"cam{i}/data.csv").write_text("1000000001,1.png\n")
    (root / "imu0/sensor.yaml").write_text(f"""
T_BS: {{data: {np.eye(4).flatten().tolist()}}}
gyroscope_noise_density: 0.1
gyroscope_random_walk: 0.1
accelerometer_noise_density: 0.1
accelerometer_random_walk: 0.1
rate_hz: 200
""")
    (root / "state_groundtruth_estimate0/data.csv").write_text("1000000001,1,0,0,0,0,0,1\n")
    times, poses = Euroc(tmp_path).reference()
    assert times[0] == 1.000000001
    np.testing.assert_allclose(poses[0, :3, 3], 0)
    (root / "cam1/data.csv").write_text("1000000002,2.png\n")
    with pytest.raises(ValueError, match="unsynchronized"):
        Euroc(tmp_path)


@pytest.mark.dataset
def test_native_openvins(tmp_path: Path) -> None:
    keys = ["EUROC_V1_01", "OPENVINS_CHECKOUT", "OPENVINS_BINARY"]
    if not all(os.getenv(k) for k in keys):
        pytest.skip("Set " + ", ".join(keys))
    root, checkout, binary = [Path(os.environ[k]) for k in keys]
    data = Euroc(root, max_frames=320)
    result = run_sensors(
        tmp_path / "trial",
        data.rig,
        {"camera": data.images(), "imu": data.inertial()},
        lambda path, rig: OpenVins(path, rig, checkout, binary),
        data.reference,
        anchor="camera",
        supported={"stereo", "imu"},
        required={"stereo", "imu"},
        sequence=root.name,
        approach="openvins",
        revision=OpenVins.revision,
        config={},
        environment={},
    )
    assert result["metrics"]["final"]["alignment_scale"] == 1
    assert 0 < result["estimate_fraction"] < 1
    assert result["statistics"]["resumed_estimates"] == 0


def test_window_endpoints(tmp_path: Path) -> None:
    data = Euroc.__new__(Euroc)
    data.root = tmp_path
    data.start_frame = 2
    data.frames = [["20", "a.png"], ["30", "b.png"]]
    (tmp_path / "imu0").mkdir()
    (tmp_path / "imu0/data.csv").write_text("".join(f"{t},1,2,3,4,5,6\n" for t in range(0, 50, 5)))
    assert [p.stamp_ns for p in data.inertial()] == [15, 20, 25, 30, 35]
    with pytest.raises(ValueError, match="Negative"):
        Euroc(tmp_path, start_frame=-1)
