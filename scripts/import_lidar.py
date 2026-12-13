"""Accuracy-only metric evaluation of external scan-end IMU/body trajectories."""

import argparse
import json
from pathlib import Path

from amber_slam.benchmark import sha256_file
from amber_slam.evaluation import evaluate, write_tum
from amber_slam.lidar_replay import read_body_trajectory


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=["voxel-slam", "2fast2lamaa"], required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--stage", choices=["online", "final"], required=True)
    for key in ("estimate", "reference", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    t = read_body_trajectory(args.estimate, args.method)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "body.tum"
    write_tum(path, t.timestamps, t.poses)
    result = {
        "method": args.method,
        "source_revision_supplied": args.revision,
        "stage": args.stage,
        "frame": "body",
        "estimate_sha256": sha256_file(args.estimate),
        "reference_sha256": sha256_file(args.reference),
        "metrics": evaluate(args.reference, path, "se3"),
    }
    (args.output / "accuracy.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
