"""Metric EuRoC replay through the separately installed FoundationVIO CLI."""

import argparse
import json
from itertools import islice
from pathlib import Path

import cv2

from slam_lab.benchmark import sha256_file
from slam_lab.bridges.foundation_vio import FoundationVIO
from slam_lab.sensor_experiment import run_sensors
from slam_lab.streams.euroc import Euroc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "output", "checkout", "python", "checkpoint"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--bias-sigmas",
        type=float,
        nargs=2,
        metavar=("ACCEL", "GYRO"),
        help="Override initial bias prior standard deviations (m/s², rad/s)",
    )
    parser.add_argument("--loops", action="store_true")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = Euroc(args.data, False, args.max_frames, start_frame=args.start_frame)
    hashes = {
        name: sha256_file(args.checkpoint / name) for name in ("config.json", "model.safetensors")
    }
    if args.stride < 1 or len(data.frames[:: args.stride]) < 10:
        parser.error("Need at least 10 sampled frames")
    result = run_sensors(
        args.output,
        data.rig,
        {"camera": islice(data.images(), 0, None, args.stride), "imu": data.inertial()},
        lambda path, rig: FoundationVIO(
            path,
            rig,
            args.checkout,
            args.python,
            data.noise,
            args.checkpoint,
            loops=args.loops,
            bias_sigmas=tuple(args.bias_sigmas) if args.bias_sigmas else None,
        ),
        data.reference,
        anchor="camera",
        supported={"rgb", "imu"},
        required={"rgb", "imu"},
        sequence=args.data.name,
        approach="foundation-vio",
        revision=FoundationVIO.revision,
        config={
            "loops": args.loops,
            "bias_sigmas": args.bias_sigmas,
            "start_frame": args.start_frame,
            "max_frames": args.max_frames,
            "sampling_stride": args.stride,
            "imu_noise": data.noise,
        },
        environment={
            "checkpoint_hashes": hashes,
            "sources": {
                p.name: sha256_file(p)
                for p in [
                    Path(__file__),
                    args.checkout / "pixi.lock",
                    *(Path(__file__).resolve().parents[1] / "src/slam_lab").rglob("*.py"),
                ]
            },
        },
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
