"""Isolate native odometry with causal registered TUM sensor depth."""

import argparse
import bisect
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from slam_lab.benchmark import sha256_file, tum_rgb_samples
from slam_lab.contracts import Array, RunStatistics
from slam_lab.diagnostics.profiling import ReplayProfiler
from slam_lab.evaluation import evaluate, write_tum
from slam_lab.streams.datasets import _list_file
from slam_lab.tracking.dual import DualPlan, replay, score


def run(directory: Path, output: Path, plan: DualPlan, k: Array, limit: int | None) -> None:
    rgb, _ = tum_rgb_samples(directory, 1)
    depth = _list_file(directory / "depth.txt")
    stamps = [t for t, _ in depth]
    if (
        not stamps
        or not np.isfinite(stamps).all()
        or np.any(np.diff(stamps) <= 0)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
    ):
        raise ValueError("Invalid depth timestamps or calibration")
    start = bisect.bisect_left([t for t, _ in rgb], stamps[0])
    samples = rgb[start:][:limit]
    if len(samples) < 3:
        raise ValueError("Need at least three frames after depth startup")
    output.mkdir(parents=True)
    used = []
    cv2.setNumThreads(1)

    def geometry(index: int, image: Array) -> tuple[Array, Array]:
        now = samples[index][0]
        timestamp, file = depth[bisect.bisect_right(stamps, now) - 1]
        if now - timestamp > 0.1:
            raise ValueError("Sensor depth more than 100 ms old")
        values = cv2.imread(str(directory / file), cv2.IMREAD_UNCHANGED)
        if values is None or values.shape != image.shape[:2] or values.dtype != np.uint16:
            raise ValueError("Expected registered 16-bit sensor depth")
        used.append((index, timestamp, file))
        return values.astype(np.float32) * 0.0002, k

    with ReplayProfiler(output / "profile", tree=True) as profile:
        begin = time.perf_counter()
        packets, keys, rows = replay(plan, samples, output, profile.wrap("sensor.depth", geometry))
        elapsed = time.perf_counter() - begin
    valid = packets[:, 1].astype(bool)
    times = np.array([t for t, _ in samples])
    stats: RunStatistics = {
        "frames": len(samples),
        "keyframes": len(keys),
        "replay_elapsed_s": elapsed,
        "end_to_end_fps": len(samples) / elapsed,
    }
    score(rows, output, stats)
    track = output / "trajectory_online.tum"
    write_tum(track, times[valid], packets[valid, 2:].reshape(-1, 4, 4))
    truth = directory / "groundtruth.txt"
    inputs = {
        "rgb": [(t, str(p.relative_to(directory)), sha256_file(p)) for t, p in samples],
        "depth": [(i, t, f, sha256_file(directory / f)) for i, t, f in used],
    }
    (output / "inputs.json").write_text(json.dumps(inputs))
    result = {
        "protocol": "Causal TUM registered RGB-D, local odometry only",
        "sequence": directory.name,
        "source_rgb_frames": len(rgb),
        "startup_skipped": start,
        "intrinsics": k.tolist(),
        "depth_m_per_unit": 0.0002,
        "engine_sha256": sha256_file(plan.engine),
        "groundtruth_sha256": sha256_file(truth),
        "command": sys.argv,
        "statistics": stats,
        "input_manifest_sha256": sha256_file(output / "inputs.json"),
        "max_depth_age_ms": max((times[i] - t) * 1000 for i, t, _ in used),
        "metrics": {mode: evaluate(truth, track, mode) for mode in ("se3", "sim3")},
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    (output / "rgbd.json").write_text(text)
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument(
        "--intrinsics", nargs=4, type=float, required=True, metavar=("FX", "FY", "CX", "CY")
    )
    parser.add_argument("--interval", type=int, default=3)
    parser.add_argument("--cpu", type=int, default=-1)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 3:
        parser.error("Need >=3 RGB frames")
    plan = DualPlan(args.engine, "fixed", args.interval, 1, args.cpu)
    fx, fy, cx, cy = args.intrinsics
    run(
        args.directory,
        args.output,
        plan,
        np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]),
        args.max_frames,
    )


if __name__ == "__main__":
    main()
