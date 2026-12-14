"""Factories for separately provisioned, pinned offline solvers.

These factories only validate local inputs and construct adapters. The caller
must pre-stage solver dependencies and weights before running a child.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..contracts import JsonObject
    from ..experiments import SlamApproach
    from ..sensors import Rig, SensorApproach


def _number(name: str, value: object, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected a number for {name}")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"Invalid {name}") from error
    if not math.isfinite(result) or result < 0 or (not allow_zero and result == 0):
        raise ValueError(f"Invalid {name}")
    return result


def _path(config: JsonObject, name: str) -> Path:
    raw = config.get(name)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise ValueError(f"Expected a local path for {name}")
    # Keep virtual environment symlinks intact.
    return Path(raw)


def _local(config: JsonObject, executable: str, *options: str) -> tuple[Path, Path, float]:
    if not isinstance(config, dict):
        raise ValueError("Expected a configuration object")
    unknown = config.keys() - {"checkout", executable, "timeout", "execution_mode", *options}
    if unknown:
        raise ValueError(f"Unknown bridge options: {sorted(unknown)}")
    if config.get("execution_mode", "offline-subprocess") != "offline-subprocess":
        raise ValueError("Expected offline-subprocess execution_mode")
    timeout = _number("timeout", config.get("timeout", 3600))
    checkout = _path(config, "checkout")
    program = _path(config, executable)
    if not checkout.is_dir():
        raise ValueError("Expected a local checkout directory")
    if not program.is_file() or not os.access(program, os.X_OK):
        raise ValueError(f"Expected a local executable for {executable}")
    return checkout, program, timeout


def _visual_inertial(rig: Rig | None, kind: str) -> Rig:
    import numpy as np

    if (
        rig is None
        or set(rig) != {"camera", "imu"}
        or rig["camera"].kind != kind
        or rig["imu"].kind != "imu"
        or not np.allclose(rig["imu"].body_from_sensor, np.eye(4))
    ):
        raise ValueError(f"Expected {kind} camera and body IMU")
    return rig


def openvins(output: Path, rig: Rig | None, config: JsonObject) -> SensorApproach:
    """EuRoC stereo and body IMU, with the pinned native executable."""
    rig = _visual_inertial(rig, "stereo")
    checkout, binary, timeout = _local(config, "binary")
    from ..bridges.openvins import OpenVins

    return OpenVins(output, rig, checkout, binary, timeout)


def foundation_vio(output: Path, rig: Rig | None, config: JsonObject) -> SensorApproach:
    """Monocular EuRoC replay with a local DA3 model and calibrated IMU noise."""
    rig = _visual_inertial(rig, "rgb")
    checkout, python, timeout = _local(
        config, "python", "checkpoint", "imu_noise", "loops", "bias_sigmas"
    )
    noise = config.get("imu_noise")
    required = {
        "accelerometer_noise_density",
        "accelerometer_random_walk",
        "gyroscope_noise_density",
        "gyroscope_random_walk",
    }
    if not isinstance(noise, dict) or not required <= noise.keys() <= required | {"update_rate"}:
        raise ValueError("Expected calibrated imu_noise")
    for key, value in noise.items():
        _number(key, value)
    loops = config.get("loops", False)
    if type(loops) is not bool:
        raise ValueError("Expected a boolean for loops")
    bias = config.get("bias_sigmas")
    sigmas = None
    if bias is not None:
        if not isinstance(bias, list) or len(bias) != 2:
            raise ValueError("Expected [accel, gyro] for bias_sigmas")
        sigmas = (_number("bias_sigmas", bias[0]), _number("bias_sigmas", bias[1]))
    checkpoint = _path(config, "checkpoint")
    for name in ("config.json", "model.safetensors"):
        if not (checkpoint / name).is_file():
            raise ValueError(f"Missing local checkpoint file {name}")
    from ..bridges.foundation_vio import FoundationVIO

    return FoundationVIO(
        output,
        rig,
        checkout,
        python,
        noise,
        checkpoint,
        loops=loops,
        bias_sigmas=sigmas,
        timeout=timeout,
    )


def mast3r_fusion(output: Path, rig: Rig | None, config: JsonObject) -> SensorApproach:
    """Monocular EuRoC replay with the separately installed MASt3R-Fusion model."""
    rig = _visual_inertial(rig, "rgb")
    checkout, python, timeout = _local(config, "python")
    if not mast3r_assets(config)[0].is_file():
        raise ValueError("Missing local MASt3R checkpoint")
    from ..bridges.mast3r_fusion import Mast3rFusion

    return Mast3rFusion(output, rig, checkout, python, timeout)


def vggt(output: Path, rig: Rig | None, config: JsonObject) -> SlamApproach:
    """RGB frame replay without a calibrated packet rig."""
    if rig is not None:
        raise ValueError("VGGT requires RGB frames without a rig")
    _local(
        config,
        "python",
        "submap_size",
        "min_disparity",
        "png_compression",
        "max_loops",
        "cpu_checkpoint",
        "spark_checkout",
    )
    for name in ("submap_size", "max_loops", "png_compression"):
        if name in config and type(config[name]) is not int:
            raise ValueError(f"Expected an integer for {name}")
    if "min_disparity" in config:
        _number("min_disparity", config["min_disparity"], allow_zero=True)
    if "cpu_checkpoint" in config or "spark_checkout" in config:
        if config.get("max_loops") != 0:
            raise ValueError("CPU replay requires max_loops=0")
        if (
            not _path(config, "cpu_checkpoint").is_file()
            or not _path(config, "spark_checkout").is_dir()
        ):
            raise ValueError("Expected local cpu_checkpoint and spark_checkout")
    from ..bridges.vggt_approach import create

    return create(output, config)


def openvins_assets(config: JsonObject) -> tuple[Path, ...]:
    return (_path(config, "binary"),)


def foundation_assets(config: JsonObject) -> tuple[Path, ...]:
    root = _path(config, "checkpoint")
    return root / "config.json", root / "model.safetensors"


def mast3r_assets(config: JsonObject) -> tuple[Path, ...]:
    return (
        _path(config, "checkout")
        / "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth",
    )
