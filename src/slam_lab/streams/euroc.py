"""EuRoC MAV pinhole cameras and body IMU. Integer timestamps until evaluation."""

import csv
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from ..contracts import Array, JsonObject
from ..sensors import RGB, Calibration, Imu, Packet, Stereo


def rows(path: Path) -> Iterator[list[str]]:
    with path.open() as stream:
        yield from csv.reader(line for line in stream if line.strip() and not line.startswith("#"))


def camera(path: Path, right: Calibration | None = None) -> Calibration:
    data = yaml.safe_load(path.read_text())
    if data["camera_model"] != "pinhole" or data["distortion_model"] != "radial-tangential":
        raise ValueError("Expected pinhole radtan camera")
    fx, fy, cx, cy = data["intrinsics"]
    return Calibration(
        "rgb" if right is None else "stereo",
        np.array(data["T_BS"]["data"]).reshape(4, 4),
        "mav",
        0,
        np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
        tuple(data["resolution"]),
        right,
        tuple(data["distortion_coefficients"]),
    )


class Euroc:
    def __init__(
        self,
        directory: Path,
        stereo: bool = True,
        max_frames: int | None = None,
        *,
        start_frame: int = 0,
    ) -> None:
        if start_frame < 0:
            raise ValueError("Negative start frame")
        self.start_frame = start_frame
        self.root = directory / "mav0"
        self.maximum = max_frames
        self.stereo = stereo
        if max_frames is not None and max_frames < 3:
            raise ValueError("Need at least three frames")
        right = camera(self.root / "cam1/sensor.yaml") if stereo else None
        imu = yaml.safe_load((self.root / "imu0/sensor.yaml").read_text())
        self.noise: JsonObject = {
            key: imu[key]
            for key in (
                "gyroscope_noise_density",
                "gyroscope_random_walk",
                "accelerometer_noise_density",
                "accelerometer_random_walk",
            )
        }
        self.noise["update_rate"] = imu["rate_hz"]
        self.rig = {
            "camera": camera(self.root / "cam0/sensor.yaml", right),
            "imu": Calibration("imu", np.array(imu["T_BS"]["data"]).reshape(4, 4), "mav", 0),
        }
        if not np.allclose(self.rig["imu"].body_from_sensor, np.eye(4)):
            raise ValueError("EuRoC bridge requires body = IMU")
        self.frames = list(rows(self.root / "cam0/data.csv"))[start_frame:][:max_frames]
        if not self.frames or (
            stereo
            and self.frames != list(rows(self.root / "cam1/data.csv"))[start_frame:][:max_frames]
        ):
            raise ValueError("Missing or unsynchronized stereo frames")

    def images(self) -> Iterator[Packet]:
        def load(sensor: str, name: str) -> Array:
            if Path(name).name != name:
                raise ValueError("Expected image basename")
            image = cv2.imread(str(self.root / sensor / "data" / name))
            if image is None:
                raise ValueError(f"Cannot decode {name}")
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        for stamp, name in self.frames:
            left = load("cam0", name)
            yield Packet(
                "camera", int(stamp), Stereo(left, load("cam1", name)) if self.stereo else RGB(left)
            )

    def inertial(self) -> Iterator[Packet]:
        end = int(self.frames[-1][0])
        lower = int(self.frames[0][0])
        preceding = None
        for stamp, *values in rows(self.root / "imu0/data.csv"):
            data = np.asarray(values, dtype=float)
            packet = Packet("imu", int(stamp), Imu(data[:3], data[3:]))
            if self.start_frame and int(stamp) < lower:
                preceding = packet
                continue
            if preceding is not None:
                yield preceding
                preceding = None
            yield packet
            if int(stamp) > end:
                break

    def reference(self) -> tuple[Array, Array]:
        data = list(rows(self.root / "state_groundtruth_estimate0/data.csv"))
        times = np.array([int(r[0]) / 1e9 for r in data])
        values = np.asarray([r[1:8] for r in data], dtype=float)
        poses = np.repeat(np.eye(4)[None], len(data), axis=0)
        poses[:, :3, 3] = values[:, :3]
        poses[:, :3, :3] = Rotation.from_quat(values[:, [4, 5, 6, 3]]).as_matrix()
        return times, poses @ self.rig["camera"].body_from_sensor
