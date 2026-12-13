"""Compare final trajectory errors on the exact intersection of RGB timestamps."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from slam_lab.benchmark import sha256_file
from slam_lab.contracts import JsonObject
from slam_lab.evaluation import evaluate, read_tum, write_tum


def compare(paths: list[Path]) -> JsonObject:
    if len(paths) < 2:
        raise ValueError("Supply at least two sequence directories")
    reference = paths[0] / "reference.tum"
    ref_hash = sha256_file(reference)
    input_hash = sha256_file(paths[0] / "inputs.json")
    samples = json.loads((paths[0] / "inputs.json").read_text())
    times = np.array([float(f"{t:.9f}") for t, _, _ in samples])
    if len(times) == 0 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid input timestamps")
    common = times
    estimates = []
    for root in paths:
        result = json.loads((root / "results.json").read_text())
        if (
            sha256_file(root / "reference.tum") != ref_hash
            or sha256_file(root / "inputs.json") != input_hash
            or result["input_manifest_sha256"] != input_hash
        ):
            raise ValueError("Require identical input and reference files")
        t, poses = read_tum(root / "trajectory.tum")
        if not np.isin(t, times).all():
            raise ValueError("Estimate outside the input timeline")
        common = np.intersect1d(common, t)
        estimates.append((t, poses))
    if len(common) < 3:
        raise ValueError("Insufficient common keyframes")
    rows = []
    with TemporaryDirectory() as temp:
        target = Path(temp) / "common.tum"
        for root, (t, poses) in zip(paths, estimates, strict=True):
            write_tum(target, common, poses[np.searchsorted(t, common)])
            rows.append(
                dict(
                    path=str(root),
                    poses=len(t),
                    estimate_fraction=len(t) / len(times),
                    metrics={mode: evaluate(reference, target, mode) for mode in ("sim3", "se3")},
                )
            )
    return dict(
        protocol="final poses at common RGB timestamps, RPE over consecutive common matches",
        inputs=len(times),
        input_manifest_sha256=input_hash,
        reference_sha256=ref_hash,
        common_frames=np.searchsorted(times, common).tolist(),
        runs=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.runs), allow_nan=False, indent=2))
