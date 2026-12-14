"""Run one calibrated EuRoC trial using separately installed upstream code."""

import argparse
import json
from pathlib import Path

import cv2

from slam_lab.benchmark import sha256_file
from slam_lab.bridges.openvins import OpenVins
from slam_lab.sensor_experiment import run_sensors
from slam_lab.streams.euroc import Euroc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "output", "checkout", "binary"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = Euroc(args.data, max_frames=args.max_frames)
    root = Path(__file__).resolve().parents[1]
    result = run_sensors(
        args.output,
        data.rig,
        {"camera": data.images(), "imu": data.inertial()},
        lambda path, rig: OpenVins(path, rig, args.checkout, args.binary),
        data.reference,
        anchor="camera",
        supported={"stereo", "imu"},
        required={"stereo", "imu"},
        sequence=args.data.name,
        approach="openvins",
        revision=OpenVins.revision,
        config={"max_frames": args.max_frames, "preset": "euroc_mav"},
        environment={
            "sources": {
                p.name: sha256_file(p)
                for p in [
                    *sorted((root / "src/slam_lab").rglob("*.py")),
                    root / "uv.lock",
                    Path(__file__),
                    root / "cpp/openvins/replay.cpp",
                    args.binary,
                ]
            },
            "opencv": cv2.__version__,
            "cpu": next(
                (
                    line.split(":", 1)[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")
                ),
                "unknown",
            ),
        },
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
