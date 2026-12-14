"""Isolated non-ROS OpenVINS replay using the pinned EuRoC stereo preset."""

from pathlib import Path

import cv2
import numpy as np
import yaml

from ..evaluation import read_tum
from ..experiments import Trajectory
from ..sensors import Imu, Packet, Rig, Stereo
from .external import run_child, verify_checkout

REVISION = "69488123ed9362dd44b6f28e7f4680abbff1442b"


class OpenVins:
    revision = REVISION
    execution_mode = "offline-subprocess"

    def __init__(
        self, output: Path, rig: Rig, checkout: Path, binary: Path, timeout: float = 3600
    ) -> None:
        verify_checkout(checkout, self.revision)
        self.config = checkout.resolve() / "config/euroc_mav/estimator_config.yaml"
        cameras = yaml.safe_load(
            (self.config.parent / "kalibr_imucam_chain.yaml").read_text().split("\n", 1)[1]
        )
        self.cam = rig["camera"]
        for i, c in enumerate((self.cam, self.cam.right)):
            preset = cameras[f"cam{i}"]
            if (
                c is None
                or c.intrinsics is None
                or c.size != tuple(preset["resolution"])
                or not np.allclose(c.body_from_sensor, preset["T_imu_cam"])
                or not np.allclose(c.intrinsics[[0, 1, 0, 1], [0, 1, 2, 2]], preset["intrinsics"])
                or len(c.distortion) != 4
                or not np.allclose(c.distortion, preset["distortion_coeffs"])
            ):
                raise ValueError("OpenVINS expects EuRoC stereo calibration")
        if set(rig) != {"camera", "imu"} or not np.allclose(rig["imu"].body_from_sensor, np.eye(4)):
            raise ValueError("Expected body IMU")
        self.rig = rig
        self.binary = binary.resolve(strict=True)
        self.output = output.resolve()
        self.timeout = timeout
        self.finished = False
        self.output.mkdir(parents=True, exist_ok=False)
        for cam in ("cam0", "cam1"):
            (output / cam).mkdir()
        self.images = (output / "images.txt").open("w")
        self.imu = (output / "imu.txt").open("w")

    def push(self, packet: Packet) -> None:
        if self.finished:
            raise RuntimeError("Replay closed")
        stamp = packet.time_ns(self.rig)
        v = packet.value
        if isinstance(v, Imu):
            print(stamp / 1e9, *v.gyro, *v.accel, file=self.imu)
        elif isinstance(v, Stereo):
            for i, image in enumerate((v.left, v.right)):
                path = self.output / f"cam{i}" / f"{stamp}.png"
                if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)):
                    raise OSError(path)
            print(stamp / 1e9, f"{stamp}.png", file=self.images)
        else:
            raise ValueError("Expected stereo or IMU")

    def close(self) -> None:
        self.finished = True
        self.images.close()
        self.imu.close()

    def finish(self) -> Trajectory:
        if self.finished:
            raise RuntimeError("Replay closed")
        self.close()
        run_child(
            [str(self.binary), str(self.config)],
            self.output,
            self.output / "upstream.log",
            self.timeout,
        )
        t, body = read_tum(self.output / "body.tum")
        return Trajectory(t, body @ self.cam.body_from_sensor)
