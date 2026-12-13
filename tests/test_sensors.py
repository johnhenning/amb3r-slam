import importlib
import json
from pathlib import Path

import numpy as np
import pytest
from test_experiments import DummyApproach

from slam_lab.experiments import Trajectory
from slam_lab.sensor_experiment import run_sensors
from slam_lab.sensors import (
    RGB,
    Calibration,
    Events,
    Gnss,
    Imu,
    Lidar,
    Packet,
    RGBBridge,
    Stereo,
    replay,
)


def test_multimodal() -> None:
    rgb = Calibration("rgb", np.eye(4), "camera", 10, np.eye(3), (4, 2))
    t = np.eye(4)
    t[0, 3] = 0.1
    image = np.zeros((2, 4, 3), np.uint8)
    rig = {
        "cam": rgb,
        "pair": Calibration("stereo", t, "camera", 10, np.eye(3), (4, 2), rgb),
        "imu": Calibration("imu", t, "host", 0),
        "gnss": Calibration("gnss", t, "host", 0),
        "events": Calibration("events", t, "host", 0, np.eye(3), (4, 2)),
        "scan": Calibration("lidar", t, "host", 0),
    }
    packets = [
        Packet("cam", 0, RGB(image)),
        Packet("pair", 2, Stereo(image, image)),
        Packet("imu", 10, Imu(np.zeros(3), np.ones(3))),
        Packet("gnss", 13, Gnss(np.zeros(3), np.eye(3))),
        Packet("events", 1, Events(np.array([[1, 1]]), np.array([-1]), np.array([0]))),
        Packet("scan", 15, Lidar(np.ones((1, 3)), np.array([0]))),
    ]
    kinds = {c.kind for c in rig.values()}
    streams = {p.sensor: [p] for p in packets}
    assert [p.sensor for p in replay(rig, streams, kinds, kinds)] == [
        "events",
        "imu",
        "cam",
        "pair",
        "gnss",
        "scan",
    ]
    with pytest.raises(ValueError):
        list(replay(rig, streams, {"imu"}, set()))
    with pytest.raises(ValueError):
        Packet("events", 1, Events(np.array([[4, 1]]), np.array([-1]), np.array([0]))).validate(rig)
    with pytest.raises(ValueError):
        Calibration("imu", -np.eye(4), "clock", 0)
    for bad in ([], [packets[0]] * 2):
        with pytest.raises(ValueError):
            list(replay(rig, {**streams, "cam": bad}, kinds, kinds))


def test_metric_bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Offline(DummyApproach):
        execution_mode = "offline-subprocess"
        revision = "test"
        diagnostics = {"submaps": 2}

        def finish(self) -> Trajectory:
            self.online = super().finish()
            return self.online

    method = Offline()

    def truth() -> tuple[np.ndarray, np.ndarray]:
        assert method.closed
        poses = np.repeat(np.eye(4)[None], 4, axis=0)
        poses[:, 0, 3] = 2 * np.arange(4)
        poses[:, 1, 3] = 2 * np.arange(4) ** 2
        return np.arange(4), poses

    result = run_sensors(
        tmp_path / "trial",
        {"cam": Calibration("rgb", np.eye(4), "host", 0, np.eye(3), (3, 3))},
        {"cam": [Packet("cam", i * 10**9, RGB(np.zeros((3, 3, 3), np.uint8))) for i in range(4)]},
        lambda _, rig: RGBBridge(rig, method),
        truth,
        anchor="cam",
        supported={"rgb"},
        required={"rgb"},
        sequence="fixture",
        approach="fixture",
        revision="test",
        environment={},
        config={},
    )
    assert result["metrics"]["final"]["ate_rmse_m"] > 1
    assert result["metrics"]["final"]["alignment_scale"] == 1
    assert result["latency_kind"] == "spooling"
    assert result["statistics"]["diagnostics"] == method.diagnostics
    assert result["metrics"]["online"] == result["metrics"]["final"]
    trial = tmp_path / "trial"
    assert (
        json.loads((trial / "profile/summary.json").read_text())["resource_scope"] == "process-tree"
    )
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    report = importlib.import_module("report_interactive").report
    report(trial, tmp_path / "report.html")
    (trial / "trajectory_online.tum").unlink()
    with pytest.raises(FileNotFoundError):
        report(trial, tmp_path / "invalid.html")
