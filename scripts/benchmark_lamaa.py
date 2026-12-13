"""Offline synthetic constant-acceleration room trial for native 2Fast-2Lamaa odometry."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from amber_slam.benchmark import sha256_file
from amber_slam.fast_lamaa import FastLamaa
from amber_slam.sensor_experiment import run_sensors
from amber_slam.sensors import Calibration, Imu, Lidar, Packet

SCANS = 20
PERIOD = 100_000_000
ACCEL = np.array([0.0, 0.4, 0.0])


def position(seconds: np.ndarray) -> np.ndarray:
    t = seconds[:, None]
    return t * np.array([0.6, 0.0, 0.0]) + 0.5 * t * t * ACCEL


def scans() -> Iterator[Packet]:
    az, el = np.meshgrid(np.arange(720) * np.pi / 360, np.linspace(-0.35, 0.35, 16), indexing="ij")
    rays = np.column_stack([np.cos(az.ravel()), np.sin(az.ravel()), np.tan(el.ravel())])
    rings = np.tile(np.arange(16), 720)
    offsets = np.arange(len(rays)) * PERIOD // len(rays)
    # Analytic ray intersections with the six walls at each return time.
    walls = np.array([5.0, 4.0, 1.4]) * np.sign(rays)
    for i in range(1, SCANS + 1):
        origin = position((i * PERIOD + offsets) * 1e-9)
        distances = np.divide(
            walls - origin, rays, out=np.full_like(rays, np.inf), where=np.abs(rays) > 1e-12
        )
        xyz = rays * distances.min(axis=1, keepdims=True)
        yield Packet("lidar", i * PERIOD, Lidar(xyz, offsets, rings))


def inertial() -> Iterator[Packet]:
    for i in range((SCANS + 2) * 20 + 1):
        yield Packet("imu", i * 5_000_000, Imu(np.zeros(3), ACCEL + [0.0, 0.0, 9.8]))


def reference() -> tuple[np.ndarray, np.ndarray]:
    times = np.arange(1, SCANS + 1) * PERIOD / 1e9
    poses = np.repeat(np.eye(4)[None], len(times), axis=0)
    poses[:, :3, 3] = position(times)
    return times, poses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkout", "binary", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = run_sensors(
        args.output,
        {
            "imu": Calibration("imu", np.eye(4), "sim", 0),
            "lidar": Calibration("lidar", np.eye(4), "sim", 0),
        },
        {"imu": inertial(), "lidar": scans()},
        lambda path, rig: FastLamaa(path, rig, args.checkout, args.binary),
        reference,
        anchor="lidar",
        supported={"imu", "lidar"},
        required={"imu", "lidar"},
        sequence="synthetic-room-v1",
        approach="2fast2lamaa-scan-odometry",
        revision=FastLamaa.revision,
        config={"scans": SCANS, "scan_period_ns": PERIOD, "threads": 1, "synthetic": True},
        environment={
            "sources": {
                p.name: sha256_file(p)
                for p in [
                    Path(__file__),
                    args.binary,
                    root / "cpp/2fast/replay.cpp",
                    root / "uv.lock",
                    *(root / "src/amber_slam").glob("*.py"),
                ]
            }
        },
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
