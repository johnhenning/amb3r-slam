"""Exercise local staging only. No external binaries, weights or network."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from slam_lab.contracts import JsonObject
from slam_lab.methods.bridges import foundation_vio, mast3r_fusion, openvins, vggt
from slam_lab.sensors import Calibration, Rig


def _rig(stereo: bool = False) -> Rig:
    transform = np.eye(4)
    transform[0, 3] = 0.1
    right = Calibration("rgb", transform, "cam", 0, np.eye(3), (4, 4), distortion=(0.0,) * 4)
    camera = Calibration(
        "stereo" if stereo else "rgb",
        np.eye(4),
        "cam",
        0,
        np.eye(3),
        (4, 4),
        right=right if stereo else None,
        distortion=(0.0,) * 4,
    )
    return {"camera": camera, "imu": Calibration("imu", np.eye(4), "imu", 0)}


def _local(root: Path) -> JsonObject:
    return {"checkout": str(root), "python": sys.executable}


def _foundation(root: Path) -> JsonObject:
    return dict(
        _local(root),
        checkpoint=str(root),
        imu_noise={
            "accelerometer_noise_density": 0.1,
            "accelerometer_random_walk": 0.2,
            "gyroscope_noise_density": 0.3,
            "gyroscope_random_walk": 0.4,
            "update_rate": 200,
        },
    )


def test_openvins_preset(tmp_path: Path) -> None:
    rig = _rig(stereo=True)
    preset = tmp_path / "config/euroc_mav"
    preset.mkdir(parents=True)
    cameras = {}
    for i, camera in enumerate((rig["camera"], rig["camera"].right)):
        assert camera is not None
        cameras[f"cam{i}"] = {
            "resolution": [4, 4],
            "T_imu_cam": camera.body_from_sensor.tolist(),
            "intrinsics": [1, 1, 0, 0],
            "distortion_coeffs": [0] * 4,
        }
    (preset / "kalibr_imucam_chain.yaml").write_text("%YAML:1.0\n" + yaml.safe_dump(cameras))
    with patch("slam_lab.bridges.openvins.verify_checkout") as verify:
        method = openvins(
            tmp_path / "run", rig, {"checkout": str(tmp_path), "binary": sys.executable}
        )
        method.close()
        verify.assert_called_once_with(tmp_path, "69488123ed9362dd44b6f28e7f4680abbff1442b")
    assert (tmp_path / "run/imu.txt").is_file()


def test_foundation_configuration(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/scarf.yaml").write_text(
        "sequence: {}\nmodel: {}\nloop_closure: {}\nimu: {}"
    )
    for name in ("config.json", "model.safetensors"):
        (tmp_path / name).touch()
    cfg = dict(_foundation(tmp_path), loops=True, bias_sigmas=[0.5, 0.1])
    with patch("slam_lab.bridges.foundation_vio.verify_checkout") as verify:
        method = foundation_vio(tmp_path / "run", _rig(), cfg)
        method.close()
        verify.assert_called_once_with(tmp_path, "a4148a6c6769a4cd16be3ab8908cf34939ec1f89")
    trial = yaml.safe_load((tmp_path / "run/trial.yaml").read_text())
    assert trial["imu"]["bias_prior_sigmas"] == [0.5] * 3 + [0.1] * 3
    assert trial["loop_closure"]["enabled"] is True


def test_mast3r_local_paths(tmp_path: Path) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config/base_euroc.yaml").write_text("dataset:\n  subsample: 2\n")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth").touch()
    with patch("slam_lab.bridges.mast3r_fusion.verify_checkout") as verify:
        method = mast3r_fusion(tmp_path / "run", _rig(), _local(tmp_path))
        method.close()
        verify.assert_called_once_with(tmp_path, "f4469ea8e05a9b556611033871b94c3da3cb5164")
    assert (tmp_path / "run/checkpoints").resolve() == tmp_path / "checkpoints"


def test_vggt_staging(tmp_path: Path) -> None:
    with patch("slam_lab.bridges.vggt_approach.verify_checkout") as verify:
        method = vggt(
            tmp_path / "run", None, dict(_local(tmp_path), png_compression=0, min_disparity=0)
        )
        method.close()
        verify.assert_called_once_with(
            tmp_path.resolve(), "35327ac28b7d193df9ccc39ba6346052bb6f1207"
        )
    assert (tmp_path / "run/rgb").is_dir()


def test_require_correct_rig(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="stereo"):
        openvins(tmp_path, _rig(), {})
    with pytest.raises(ValueError, match="rgb"):
        mast3r_fusion(tmp_path, _rig(stereo=True), {})
    with pytest.raises(ValueError, match="IMU"):
        foundation_vio(tmp_path, None, {})
    with pytest.raises(ValueError, match="without a rig"):
        vggt(tmp_path, _rig(), {})


@pytest.mark.parametrize(
    "options",
    [
        {"unknown": 0},
        {"checkout": ""},
        {"python": None},
        {"timeout": 0},
        {"timeout": True},
        {"timeout": float("inf")},
        {"execution_mode": "online"},
        {"submap_size": 2.5},
        {"png_compression": "4"},
        {"max_loops": True},
        {"min_disparity": float("nan")},
        {"cpu_checkpoint": "missing", "max_loops": 0},
    ],
)
def test_reject_invalid_config_before_staging(tmp_path: Path, options: JsonObject) -> None:
    with pytest.raises(ValueError):
        vggt(tmp_path / "run", None, _local(tmp_path) | options)
    assert not (tmp_path / "run").exists()


def test_reject_invalid_inertial_configuration(tmp_path: Path) -> None:
    cfg = _foundation(tmp_path)
    for option in [
        {"loops": "false"},
        {"bias_sigmas": [1]},
        {"bias_sigmas": [True, 0.1]},
        {"imu_noise": {}},
        {"imu_noise": cfg["imu_noise"] | {"update_rate": -1}},
    ]:
        with pytest.raises(ValueError, match="loops|bias_sigmas|imu_noise|update_rate"):
            foundation_vio(tmp_path / "run", _rig(), cfg | option)
    with pytest.raises(ValueError, match="checkpoint"):
        foundation_vio(tmp_path / "run", _rig(), cfg)
    assert not (tmp_path / "run").exists()
