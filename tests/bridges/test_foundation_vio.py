import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from slam_lab.bridges.foundation_vio import FoundationVIO
from slam_lab.sensors import RGB, Calibration, Imu, Packet


@pytest.mark.parametrize("upstream", [False, True])
def test_foundation_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upstream: bool
) -> None:
    if upstream:
        if not os.getenv("FOUNDATIONVIO_CHECKOUT"):
            pytest.skip("Set FOUNDATIONVIO_CHECKOUT for pinned loader test")
        checkout = Path(os.environ["FOUNDATIONVIO_CHECKOUT"])
        monkeypatch.syspath_prepend(str(checkout))
    else:
        checkout = tmp_path
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs/scarf.yaml").write_text(
            "sequence: {}\nmodel: {}\nloop_closure: {}\nimu: {}"
        )
        monkeypatch.setattr("slam_lab.bridges.foundation_vio.verify_checkout", lambda *_: None)
    out = tmp_path / "trial"
    t = np.eye(4)
    t[0, 3] = 0.15
    rig = {
        "camera": Calibration("rgb", t, "cam", 5, np.eye(3), (4, 4)),
        "imu": Calibration("imu", np.eye(4), "imu", 0),
    }
    noise = {
        "accelerometer_noise_density": 0.1,
        "accelerometer_random_walk": 0.2,
        "gyroscope_noise_density": 0.3,
        "gyroscope_random_walk": 0.4,
    }
    app = FoundationVIO(
        out,
        rig,
        checkout,
        Path(sys.executable),
        noise,
        tmp_path,
        bias_sigmas=None if upstream else (0.5, 0.1),
    )
    stamps = [1403715273262142976 + i * 50_000_000 for i in range(3)]
    for stamp in stamps:
        app.push(Packet("imu", stamp, Imu(np.ones(3), np.zeros(3))))
        app.push(Packet("camera", stamp - 5, RGB(np.zeros((4, 4, 3), np.uint8))))

    def check(command: list[str], cwd: Path, log: Path, timeout: float) -> None:
        cfg = yaml.safe_load((cwd / "trial.yaml").read_text())
        assert command[-2:] == ["--sequence", "trial"] and cfg["sequence"]["img_stride"] == 1
        if upstream:
            cfg["sequence"]["sequence_name"] = "trial"
            loader = importlib.import_module("foundation_vio.io.load").make_loader(cfg)
            assert [loader.get_timestamp_ns(p) for p in loader.fetch_image_from_dir()] == stamps
            assert list(loader.fetch_imu_data().time) == stamps
            assert loader.fetch_imu_params() == (0.1, 0.2, 0.3, 0.4)
            np.testing.assert_allclose(loader.fetch_T_cam_imu(), np.linalg.inv(t))
        else:
            assert cfg["imu"]["bias_prior_sigmas"] == [0.5] * 3 + [0.1] * 3
        result = cwd / "results/trial/test"
        result.mkdir(parents=True)
        (result / "tum_poses.csv").write_text(
            "".join(f"{s // 10**9}.{s % 10**9:09d} 0 0 0 0 0 0 1\n" for s in stamps)
        )

    monkeypatch.setattr("slam_lab.bridges.foundation_vio.run_child", check)
    traj = app.finish()
    np.testing.assert_array_equal(traj.timestamps, [s / 1e9 for s in stamps])
    np.testing.assert_allclose(traj.poses[:, 0, 3], 0.15)
    app.close()
    with pytest.raises(RuntimeError):
        app.finish()
