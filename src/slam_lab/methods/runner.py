"""Bind a selected method to an existing replay protocol."""

import json
from itertools import islice
from pathlib import Path
from typing import cast

from ..benchmark import sha256_file
from ..contracts import JsonObject
from ..experiments import SlamApproach, run_experiment
from ..sensor_experiment import run_sensors
from ..sensors import Kind, Rig, SensorApproach
from .registry import Method, source_revision


def replay(
    method: Method,
    data: Path,
    output: Path,
    *,
    config: JsonObject | None = None,
    stride: int | None = None,
    max_frames: int | None = None,
) -> JsonObject:
    """Run one fresh instance. Only calibration and method options reach the factory."""
    step = method.stride if stride is None else stride
    if (
        type(step) is not int
        or step < 1
        or (max_frames is not None and (type(max_frames) is not int or max_frames < 3))
    ):
        raise ValueError("Expected positive stride and at least three frames")
    if config is not None and not isinstance(config, dict):
        raise ValueError("Expected a JSON configuration object")
    options = json.loads(json.dumps(config or {}, allow_nan=False))
    missing = set(method.requires) - options.keys()
    if missing:
        raise ValueError(f"Missing method options: {sorted(missing)}")
    environment: JsonObject = {"method": method.describe(), "slam_lab_sha256": source_revision()}
    if method.assets is not None:
        environment["assets"] = [
            {"name": p.name, "sha256": sha256_file(p)} for p in method.assets(options)
        ]
    if method.profile == "tum-rgb":
        if method.min_camera_frames > 3:
            from ..benchmark import tum_rgb_samples

            samples, _ = tum_rgb_samples(data, step, max_frames)
            if len(samples) < method.min_camera_frames:
                raise ValueError(f"Need at least {method.min_camera_frames} sampled camera frames")
        return run_experiment(
            data,
            output,
            lambda path: cast(SlamApproach, method.factory(path, None, options)),
            approach=method.name,
            revision=method.revision,
            config=options,
            stride=step,
            max_frames=max_frames,
            environment=environment,
        )

    def create(path: Path, rig: Rig) -> SensorApproach:
        return cast(SensorApproach, method.factory(path, rig, options))

    kinds: set[Kind]
    if method.profile == "tum-rgbd":
        from ..streams.tum import TumRGBD

        source = TumRGBD(data, stride=step, max_frames=max_frames)
        count = len(source.paired_indices)
        streams = {"camera": source.packets()}
        kinds = {"rgbd"}
        settings = source.config
    else:
        from ..streams.euroc import Euroc

        stereo = method.profile == "euroc-stereo-imu"
        source = Euroc(data, stereo=stereo, max_frames=max_frames)
        count = len(range(0, len(source.frames), step))
        if method.imu_noise:
            if "imu_noise" in options:
                raise ValueError("IMU noise is supplied by calibration")
            options["imu_noise"] = source.noise
        streams = {"camera": islice(source.images(), 0, None, step), "imu": source.inertial()}
        kinds = {"stereo" if stereo else "rgb", "imu"}
        settings = {"sampling_stride": step, "max_frames": max_frames}
    if count < method.min_camera_frames:
        raise ValueError(f"Need at least {method.min_camera_frames} sampled camera frames")
    return run_sensors(
        output,
        source.rig,
        streams,
        create,
        source.reference,
        anchor="camera",
        supported=kinds,
        required=kinds,
        sequence=data.name,
        approach=method.name,
        revision=method.revision,
        config={**settings, "method": options},
        environment=environment,
    )
