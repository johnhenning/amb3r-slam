"""Replay one local TUM Freiburg 1 sequence without consulting reference poses during tracking."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from slam_lab.benchmark import sha256_file
from slam_lab.contracts import Array
from slam_lab.evaluation import associate, read_tum
from slam_lab.rgbd import RGBDOdometry
from slam_lab.rgbd_gaps import depth_outages, pose_gaps
from slam_lab.sensor_experiment import run_sensors
from slam_lab.sensors import RGBD, Calibration, Packet
from slam_lab.streams.datasets import _list_file


def packets(
    root: Path, pairs: list[tuple[tuple[float, str], tuple[float, str]]], outages: Array
) -> Iterator[Packet]:
    for ((t, image), (dt, depth)), drop in zip(pairs, outages, strict=True):
        rgb = cv2.imread(str(root / image), cv2.IMREAD_COLOR)
        z = cv2.imread(str(root / depth), cv2.IMREAD_UNCHANGED)
        if rgb is None or z is None or z.dtype != np.uint16:
            raise ValueError("Invalid TUM RGB or depth PNG")
        if drop:
            z.fill(0)
        yield Packet(
            "camera",
            round(t * 1e9),
            RGBD(
                cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), z.astype(np.float32) / 5000, round(dt * 1e9)
            ),
        )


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
    if not directory.name.startswith("rgbd_dataset_freiburg1_"):
        parser.error("Expected a Freiburg 1 directory")
    images = _list_file(directory / "rgb.txt")
    depths = _list_file(directory / "depth.txt")
    ids, dids = associate(np.array([x[0] for x in images]), np.array([d[0] for d in depths]))
    pairs = [(images[i], depths[j]) for i, j in zip(ids, dids)]
    outages = depth_outages(len(pairs), args.drop_depth, args.period)
    k = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
    root = Path(__file__).resolve().parents[1]
    result = run_sensors(
        args.output,
        {"camera": Calibration("rgbd", np.eye(4), "tum", 0, k, (640, 480))},
        {"camera": packets(directory, pairs, outages)},
        lambda _, rig: RGBDOdometry(rig),
        lambda: read_tum(directory / "groundtruth.txt"),
        anchor="camera",
        supported={"rgbd"},
        required={"rgbd"},
        sequence=directory.name,
        approach="rgbd-lk-3d",
        revision=sha256_file(root / "src/slam_lab/rgbd.py"),
        config={
            "source_rgb": len(images),
            "drop_depth": args.drop_depth,
            "period": args.period,
            "source_depth": len(depths),
            "pair_tolerance_ms": 20,
            "units_per_meter": 5000,
        },
        environment={
            "opencv": cv2.__version__,
            "sources": {
                p.name: sha256_file(p)
                for p in [
                    *sorted((root / "src/slam_lab").rglob("*.py")),
                    root / "uv.lock",
                    Path(__file__),
                ]
            },
        },
    )
    poses, _ = read_tum(args.output / "trajectory.tum")
    reference, _ = read_tum(args.output / "reference.tum")
    _, scored = associate(reference, poses)
    rgb = np.array([round(t * 1e9) / 1e9 for t, _ in images])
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
