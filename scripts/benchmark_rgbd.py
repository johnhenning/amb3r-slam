"""Replay one local TUM Freiburg 1 sequence without consulting reference poses during tracking."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from slam_lab.benchmark import sha256_file, source_manifest
from slam_lab.evaluation import associate, read_tum
from slam_lab.rgbd import RGBDOdometry
from slam_lab.rgbd_gaps import pose_gaps
from slam_lab.sensor_experiment import run_sensors
from slam_lab.streams.tum import TumRGBD


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--drop-depth", type=int, default=0, help="Blank the first N depth frames per period"
    )
    parser.add_argument("--period", type=int, default=30, help="Cycle length in paired frames")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    directory = args.data
    try:
        source = TumRGBD(directory, drop_depth=args.drop_depth, period=args.period)
    except ValueError as exc:
        parser.error(str(exc))
    root = Path(__file__).resolve().parents[1]
    result = run_sensors(
        args.output,
        source.rig,
        {"camera": source.packets()},
        lambda _, rig: RGBDOdometry(rig),
        source.reference,
        anchor="camera",
        supported={"rgbd"},
        required={"rgbd"},
        sequence=directory.name,
        approach="rgbd-lk-3d",
        revision=sha256_file(root / "src/slam_lab/rgbd.py"),
        config=source.config,
        environment={
            "opencv": cv2.__version__,
            "sources": source_manifest(
                root,
                root / "uv.lock",
                Path(__file__),
            ),
        },
    )
    poses, _ = read_tum(args.output / "trajectory.tum")
    reference, _ = read_tum(args.output / "reference.tum")
    _, scored = associate(reference, poses)
    rgb, ids, outages = source.rgb_times, source.paired_indices, source.outages
    estimated = np.isin(rgb, poses)
    paired = estimated[ids]
    if paired.sum() != len(poses) or paired[outages].any():
        raise ValueError("Unexpected pose outside available depth frames")
    coverage = {
        "masked_pairs": int(outages.sum()),
        "missing_with_depth_enabled": int((~paired & ~outages).sum()),
        "paired_to_pose": pose_gaps(rgb[ids], paired),
        "rgb_to_pose": pose_gaps(rgb, estimated),
        "rgb_to_scored": pose_gaps(rgb, np.isin(rgb, poses[scored])),
        "metrics": result["metrics"]["final"],
    }
    (args.output / "coverage.json").write_text(json.dumps(coverage, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
