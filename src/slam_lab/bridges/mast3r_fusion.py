"""Experimental MASt3R-Fusion EuRoC VI bridge. No upstream code or weights bundled."""

import csv
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation

from ..experiments import Trajectory
from ..sensors import RGB, Imu, Packet, Rig
from .external import run_child, verify_checkout


def parse_updates(path: Path, stamps: list[int]) -> Trajectory:
    """Last available camera estimate per ID, including revised keyframes."""
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape[1] != 17 or not np.isfinite(rows).all():
        raise ValueError("Expected 17 finite fields per MASt3R update")
    poses: dict[int, np.ndarray] = {}
    for row in rows:
        i = int(row[15])
        if (
            i != row[15]
            or not 0 <= i < len(stamps)
            or abs(row[0] - stamps[i] / 1e9) > 5e-7
            or row[16] not in (0, 1)
        ):
            raise ValueError("Invalid MASt3R frame association")
        if not np.isclose(np.linalg.norm(row[4:8]), 1, atol=1e-4) or row[8] <= 0:
            raise ValueError("Invalid MASt3R rotation or scale")
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(row[4:8]).as_matrix()
        pose[:3, 3] = row[1:4]
        poses[i] = pose
    times = np.array([stamp / 1e9 for stamp in stamps])
    ids = sorted(poses)
    trajectory = Trajectory(times[ids], np.stack([poses[i] for i in ids]))
    trajectory.validate(times)
    return trajectory


class Mast3rFusion:
    revision = "f4469ea8e05a9b556611033871b94c3da3cb5164"
    execution_mode = "offline-subprocess"

    def __init__(
        self, output: Path, rig: Rig, checkout: Path, python: Path, timeout: float = 3600
    ) -> None:
        verify_checkout(checkout, self.revision)
        self.root = output.resolve()
        self.checkout = checkout.resolve()
        self.python = python.absolute()
        self.timeout = timeout
        self.rig = rig
        if (
            set(rig) != {"camera", "imu"}
            or rig["camera"].kind != "rgb"
            or rig["imu"].kind != "imu"
            or not np.allclose(rig["imu"].body_from_sensor, np.eye(4))
        ):
            raise ValueError("Expected EuRoC RGB and body IMU")
        cam = rig["camera"]
        k = cam.intrinsics
        assert k is not None and cam.size is not None
        if len(cam.distortion) != 4:
            raise ValueError("Expected four radtan coefficients")
        intrinsics = k[[0, 1, 0, 1], [0, 1, 2, 2]].tolist()
        self.mav = self.root / "euroc/trial/mav0"
        (self.mav / "cam0/data").mkdir(parents=True, exist_ok=False)
        (self.mav / "imu0").mkdir()
        (self.root / "checkpoints").symlink_to(
            (self.checkout / "checkpoints").resolve(strict=True), target_is_directory=True
        )
        (self.mav / "cam0/sensor.yaml").write_text(
            yaml.safe_dump(
                {
                    "resolution": list(cam.size),
                    "intrinsics": intrinsics,
                    "distortion_coefficients": list(cam.distortion),
                }
            )
        )
        (self.root / "calib.yaml").write_text(
            yaml.safe_dump(
                {
                    "width": cam.size[0],
                    "height": cam.size[1],
                    "calibration": [*intrinsics, *cam.distortion],
                    "Tic": cam.body_from_sensor.tolist(),
                }
            )
        )
        # Sampling is owned by the parent. Preserve upstream's YAML number parser.
        original = (self.checkout / "config/base_euroc.yaml").read_text()
        if original.count("subsample: 2") != 1:
            raise ValueError("Unexpected upstream sampling preset")
        (self.root / "config.yaml").write_text(original.replace("subsample: 2", "subsample: 1"))
        self.images = (self.mav / "cam0/data.csv").open("w", newline="")
        self.imu = (self.mav / "imu0/data.csv").open("w", newline="")
        self.stamps: list[int] = []
        self.closed = False

    def push(self, packet: Packet) -> None:
        if self.closed:
            raise RuntimeError("Closed replay")
        stamp = packet.time_ns(self.rig)
        v = packet.value
        if isinstance(v, Imu):
            csv.writer(self.imu).writerow([stamp, *v.gyro, *v.accel])
        elif isinstance(v, RGB):
            Image.fromarray(v.image).save(self.mav / f"cam0/data/{stamp}.png")
            csv.writer(self.images).writerow([stamp, f"{stamp}.png"])
            self.stamps.append(stamp)
        else:
            raise ValueError("Unsupported observation")

    def close(self) -> None:
        self.closed = True
        self.images.close()
        self.imu.close()

    def finish(self) -> Trajectory:
        if self.closed:
            raise RuntimeError("Closed replay")
        self.close()
        run_child(
            [
                str(self.python),
                str(self.checkout / "main.py"),
                "--dataset",
                str(self.mav.parent),
                "--config",
                "config.yaml",
                "--calib",
                "calib.yaml",
                "--imu_path",
                str(self.mav / "imu0/data.csv"),
                "--imu_dt",
                "0.0",
                "--end_at",
                str(len(self.stamps)),
                "--result_path",
                "updates.txt",
                "--no-viz",
            ],
            self.root,
            self.root / "upstream.log",
            self.timeout,
        )
        return parse_updates(self.root / "updates.txt", self.stamps)
