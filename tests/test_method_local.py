"""Exercise both local method boundaries without model downloads."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from slam_lab.approaches import AmberApproach
from slam_lab.methods.local import amber, rgbd
from slam_lab.sensors import RGBD, Calibration, Packet
from tests.support import OracleModel


def test_rgbd_contract_and_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "depth_anything_3", None)
    k = np.array([[100.0, 0, 64], [0, 100, 64], [0, 0, 1]])
    rig = {"camera": Calibration("rgbd", np.eye(4), "camera", 100, k, (128, 128))}
    for invalid in (None, {}, {**rig, "second": rig["camera"]}):
        with pytest.raises(ValueError):
            rgbd(tmp_path, invalid, {})
    with pytest.raises(ValueError):
        rgbd(tmp_path, rig, {"extra": True})
    tracker = rgbd(tmp_path, rig, {})
    image = np.random.default_rng(41).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    tracker.push(Packet("camera", 0, RGBD(image, np.ones((128, 128), np.float32), 0)))
    result = tracker.finish()
    tracker.close()
    tracker.close()
    np.testing.assert_array_equal(result.timestamps, [100 / 1e9])
    np.testing.assert_array_equal(result.poses, np.eye(4)[None])


def test_amber_validates_before_model_loading(tmp_path: Path) -> None:
    torch_file = tmp_path / "model.pt"
    torch_file.touch()
    (tmp_path / "config.json").touch()
    with patch("slam_lab.adapters.DA3Model") as da3, patch("slam_lab.adapters.TorchModel") as torch:
        with pytest.raises(ValueError, match="rig"):
            amber(tmp_path, {}, {"checkpoint": str(torch_file)})
        for config in [
            {},
            {"checkpoint": None},
            {"checkpoint": "depth-anything/DA3-SMALL"},
            {"checkpoint": str(tmp_path)},
            {"checkpoint": ""},
            *[
                {"checkpoint": str(torch_file), key: value}
                for key, value in [
                    ("execution_mode", "unknown"),
                    ("window", 5),
                    ("stride", True),
                    ("stride", 0),
                    ("resolution", 168),
                    ("extra", True),
                ]
            ],
        ]:
            with pytest.raises(ValueError):
                amber(tmp_path, None, config)
        da3.assert_not_called()
        torch.assert_not_called()


def test_local_da3_resolves_directory_and_uses_separate_models(tmp_path: Path) -> None:
    (tmp_path / "config.json").touch()
    (tmp_path / "model.safetensors").touch()
    with patch("slam_lab.adapters.DA3Model", side_effect=[OracleModel(), OracleModel()]) as model:
        options = {"checkpoint": str(tmp_path), "resolution": 252, "window": 6}
        with pytest.raises(ValueError, match="resolution"):
            amber(tmp_path, None, {**options, "resolution": 0})
        trial = amber(tmp_path / "trial", None, options)
        assert isinstance(trial, AmberApproach)
        try:
            assert model.call_count == 2
            model.assert_called_with(str(tmp_path.resolve()), "cpu", 252)
            assert trial.system.asynchronous and trial.system.config.window == 6
            assert trial.execution_mode == "concurrent"
            assert trial.system.frontend.model is not trial.system.backend.model
        finally:
            trial.close()


def test_local_torch_sequential(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    path.touch()
    with patch("slam_lab.adapters.TorchModel", side_effect=[OracleModel(), OracleModel()]) as model:
        trial = amber(
            tmp_path / "trial", None, {"checkpoint": str(path), "execution_mode": "sequential"}
        )
        assert isinstance(trial, AmberApproach)
        try:
            model.assert_called_with(path.resolve())
            assert not trial.system.asynchronous
        finally:
            trial.close()
