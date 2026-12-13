"""Export verified capacity trials and paced pose traces for the private explorer."""

import argparse
import json
from pathlib import Path

import numpy as np

from slam_lab.contracts import JsonObject
from slam_lab.evaluation import evaluate


def trace(path: Path, stats: JsonObject) -> JsonObject:
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if rows.shape != (stats["frames"], 4) or len(rows) < 2:
        raise ValueError("Unexpected deadline trace shape")
    release, ready, lag, slack = rows.T
    count = int(np.count_nonzero(ready[:-1] >= release[1:]))
    if (
        not np.isfinite(rows[:, :3]).all()
        or np.any(np.diff(release) <= 0)
        or np.any(ready < release)
        or np.any(np.diff(ready) < 0)
        or not np.isnan(slack[-1])
        or not np.allclose(lag, (ready - release) * 1000)
        or not np.allclose(slack[:-1], (release[1:] - ready[:-1]) * 1000)
        or stats["deadlines"] != len(rows) - 1
        or stats["missed_deadlines"] != count
    ):
        raise ValueError("Inconsistent pose deadlines")
    for p in (50, 95, 99):
        if not np.isclose(stats[f"online_latency_ms_p{p}"], np.percentile(lag, p)):
            raise ValueError("Inconsistent online latency")
    return dict(delay=lag.round(3).tolist(), budget=(np.diff(release) * 1000).round(3).tolist())


def read(path: Path, group: str, root: Path) -> JsonObject:
    r = json.loads(path.read_text())
    s = r["statistics"]
    parent = path.parent
    profile = json.loads((parent / "profile/summary.json").read_text())
    env = json.loads((parent.parent / "environment.json").read_text())
    seq = r["sequence"]
    if (
        seq not in ("rgbd_dataset_freiburg1_xyz", "rgbd_dataset_freiburg1_desk")
        or parent.name != seq
        or env["gpu"]["model"] != "NVIDIA L4"
        or env["resolution"] != 168
    ):
        raise ValueError(f"Unexpected protocol in {path}")
    for kind, filename in [("online", "trajectory_online.tum"), ("corrected", "trajectory.tum")]:
        actual = evaluate(parent / "reference.tum", parent / filename)
        saved = r["metrics"][kind]
        if (
            abs(actual["ate_rmse_m"] - saved["ate_rmse_m"]) > 1e-8
            or actual["matched_poses"] != saved["matched_poses"]
        ):
            raise ValueError(f"Trajectory mismatch in {path}")
    ref = json.loads((root / "tum_cpu_2026-09-25" / seq / "results.json").read_text())
    baseline = json.loads((root / "tum_cpu_2026-09-25/environment.json").read_text())
    config = {k: v for k, v in r["config"].items() if k != "batched_graph"}
    if (
        config != ref["config"]
        or baseline["checkpoint_hashes"] != env["checkpoint_hashes"]
        or ref["groundtruth_sha256"] != r["groundtruth_sha256"]
    ):
        raise ValueError("Different reference, checkpoint or graph protocol")
    if r["sampling_stride"] == 10:
        if r["input_manifest_sha256"] != ref["input_manifest_sha256"]:
            raise ValueError("Mismatched full route inputs")
    elif (
        r["sampling_stride"] != 1
        or seq != "rgbd_dataset_freiburg1_xyz"
        or r["sampled_frames"] != 80
    ):
        raise ValueError("Expected native-rate xyz prefix")
    t = r["sampled_duration_s"]
    entry: JsonObject = dict(
        seq=seq.split("_")[-1],
        id=parent.parent.name,
        group=group,
        batched=r["config"]["batched_graph"],
        stride=r["sampling_stride"],
        frames=r["sampled_frames"],
        seconds=t,
        wall=s["replay_elapsed_s"],
        factor=t / s["replay_elapsed_s"],
        fps=s["end_to_end_fps"],
        graph=profile["stages"]["graph.optimize"]["wall_sum_s"],
        gpu=profile["gpu"]["mean_utilization_pct"],
        online=r["metrics"]["online"]["ate_rmse_m"],
        ate=r["metrics"]["corrected"]["ate_rmse_m"],
        matched=r["metrics"]["corrected"]["matched_poses"],
        stats=s,
        commit=(parent.parents[1] / "commit").read_text().strip(),
        inputs=r["input_manifest_sha256"],
    )
    if "deadlines" in s:
        entry.update(trace(parent / "deadlines.csv", s))
    return entry


def export(root: Path, output: Path) -> None:
    rows = []
    for group in ("batch", "paced"):
        bundle = root / f"l4-{group}" / "bundle"
        if (bundle / "done").read_text().strip() != "0":
            raise ValueError(f"Failed {group} bundle")
        for path in sorted((bundle / "artifacts").glob("*/*/results.json")):
            rows.append(read(path, group, root))
    native = [r for r in rows if r["stride"] == 1]
    if {("delay" in r) for r in native} != {True, False} or len({r["inputs"] for r in native}) != 1:
        raise ValueError("Require matching paced and unpaced native inputs")
    payload = json.dumps(rows, allow_nan=False)
    with output.open("x") as stream:
        stream.write("const robot=" + payload + ";\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("reports"))
    args = parser.parse_args()
    export(args.root, args.output)
