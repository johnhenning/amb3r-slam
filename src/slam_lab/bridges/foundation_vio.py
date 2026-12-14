"""FoundationVIO default loader bridge. The staged replay contains no truth."""

import csv
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from ..contracts import JsonObject
from ..evaluation import read_tum
from ..experiments import Trajectory
from ..sensors import RGB, Imu, Packet, Rig
from .external import run_child, verify_checkout


class FoundationVIO:
    revision = "a4148a6c6769a4cd16be3ab8908cf34939ec1f89"
    execution_mode = "offline-subprocess"

    def __init__(
        self,
        output: Path,
        rig: Rig,
        checkout: Path,
        python: Path,
        noise: JsonObject,
        checkpoint: Path,
        *,
        loops: bool = False,
        bias_sigmas: tuple[float, float] | None = None,
        timeout: float = 3600,
    ) -> None:
        verify_checkout(checkout, self.revision)
        if (
            set(rig) != {"camera", "imu"}
            or rig["camera"].kind != "rgb"
            or rig["imu"].kind != "imu"
            or not np.allclose(rig["imu"].body_from_sensor, np.eye(4))
        ):
            raise ValueError("Expected single RGB camera and body IMU")
        self.cam = rig["camera"]
        self.rig = rig
        self.root = output.resolve()
        self.checkout = checkout.resolve()
        self.python = python.absolute()
        self.timeout = timeout
        self.stamps: set[int] = set()
        self.closed = False
        self.seq = self.root / "input" / "trial"
        (self.seq / "images").mkdir(parents=True, exist_ok=False)
        k = self.cam.intrinsics
        assert k is not None
        chain = {
            "cam0": {
                "intrinsics": k[[0, 1, 0, 1], [0, 1, 2, 2]].tolist(),
                "T_cam_imu": np.linalg.inv(self.cam.body_from_sensor).tolist(),
                "timeshift_cam_imu": 0.0,
            }
        }
        (self.seq / "cam.yaml").write_text(yaml.safe_dump(chain))
        (self.seq / "imu.yaml").write_text(yaml.safe_dump({"imu0": noise}))
        cfg = yaml.safe_load((checkout / "configs/scarf.yaml").read_text())
        if bias_sigmas is not None:
            if not np.isfinite(bias_sigmas).all() or min(bias_sigmas) <= 0:
                raise ValueError("Expected positive bias standard deviations")
            accel, gyro = bias_sigmas
            cfg["imu"]["bias_prior_sigmas"] = [accel] * 3 + [gyro] * 3
        cfg["files"] = {
            "dataset_dir": str(self.seq.parent),
            "image_dir": "images",
            "imu_file": "imu.csv",
            "intrinsics_file": "cam.yaml",
            "extrinsics_file": "cam.yaml",
            "camera_key": "cam0",
            "imu_params_file": "imu.yaml",
        }
        cfg["sequences"] = {"trial": {"sequence.sequence_name": "trial"}}
        cfg["sequence"]["img_stride"] = 1
        cfg["model"]["model_id"] = str(checkpoint.resolve(strict=True))
        cfg["loop_closure"]["enabled"] = loops
        (self.root / "trial.yaml").write_text(yaml.safe_dump(cfg))
        self.imu = (self.seq / "imu.csv").open("w", newline="")
        self.writer = csv.writer(self.imu)
        self.writer.writerow(["time", "wx", "wy", "wz", "ax", "ay", "az"])

    def push(self, packet: Packet) -> None:
        if self.closed:
            raise RuntimeError("Replay closed")
        t = packet.time_ns(self.rig)
        v = packet.value
        if t < 0:
            raise ValueError("Expected nonnegative timestamps")
        if isinstance(v, Imu):
            self.writer.writerow([t, *v.gyro, *v.accel])
        elif isinstance(v, RGB):
            image = v.image
            if self.cam.distortion:
                assert self.cam.intrinsics is not None
                image = cv2.undistort(
                    image, self.cam.intrinsics, np.array(self.cam.distortion, dtype=float)
                )
            Image.fromarray(image).save(self.seq / "images" / f"{t // 10**9}.{t % 10**9:09d}.png")
            self.stamps.add(t)
        else:
            raise ValueError("Unsupported observation")

    def close(self) -> None:
        self.closed = True
        self.imu.close()

    def finish(self) -> Trajectory:
        if self.closed:
            raise RuntimeError("Replay closed")
        self.close()
        # Run from the fresh trial directory so results cannot collide across runs.
        launch = "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module('foundation_vio.run',run_name='__main__')"
        run_child(
            [
                str(self.python),
                "-c",
                launch,
                str(self.checkout),
                "--config",
                "trial.yaml",
                "--sequence",
                "trial",
            ],
            self.root,
            self.root / "upstream.log",
            self.timeout,
        )
        files = list((self.root / "results/trial").glob("*/tum_poses.csv"))
        if len(files) != 1:
            raise ValueError("Expected one FoundationVIO trajectory")
        _, body = read_tum(files[0])
        # Parse integer ns before converting to the runner's float seconds.
        stamps = [
            Decimal(row.split()[0]) * 10**9
            for row in files[0].read_text().splitlines()
            if row.strip() and not row.startswith("#")
        ]
        if any(t not in self.stamps for t in stamps):
            raise ValueError("Unknown FoundationVIO image time")
        return Trajectory(
            np.array([int(t) / 1e9 for t in stamps]), body @ self.cam.body_from_sensor
        )
