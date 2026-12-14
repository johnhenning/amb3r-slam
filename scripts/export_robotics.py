"""Export verified capacity trials and paced pose traces for the private explorer."""

import argparse
import hashlib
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


def read(path: Path, group: str, cpu: Path) -> JsonObject:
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
    ref = json.loads((cpu / seq / "results.json").read_text())
    baseline = json.loads((cpu / "environment.json").read_text())
    reference_config = dict(ref["config"])
    if reference_config.pop("batched_graph", False) is not False:
        raise ValueError("Expected an unbatched CPU reference")
    config = {k: v for k, v in r["config"].items() if k != "batched_graph"}
    if (
        config != reference_config
        or baseline["checkpoint_hashes"] != env["checkpoint_hashes"]
        or ref["groundtruth_sha256"] != r["groundtruth_sha256"]
    ):
        raise ValueError("Different reference, checkpoint or graph protocol")
    if group in ("matched", "control", "accum"):
        if (
            r["sampling_stride"] != 1
            or seq != "rgbd_dataset_freiburg1_xyz"
            or r["sampled_frames"] not in (80, r["source_rgb_frames"])
            or not r["config"]["batched_graph"]
            or hashlib.sha256((parent / "inputs.json").read_bytes()).hexdigest()
            != r["input_manifest_sha256"]
        ):
            raise ValueError("Invalid native hybrid protocol")
    elif r["sampling_stride"] == 10:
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
    if group in ("matched", "control", "accum"):
        # The dense control never imports the optional TensorRT module.
        # Verify all shared Python sources even across the precision fix.
        shared = sorted(
            (name, digest)
            for name, digest in env["sources"].items()
            if name not in {"src/slam_lab/trt_mlp.py", "src/slam_lab/learning/trt_mlp.py"}
        )
        if not shared:
            raise ValueError("Missing source hashes")
        entry.update(
            shared_sha=hashlib.sha256(json.dumps(shared).encode()).hexdigest(),
            native="keyframes" in s,
            trt=env.get("tensorrt"),
            rpe=r["metrics"]["online"]["rpe_translation_rmse_m"],
        )
        if entry["native"]:
            keys = json.loads((parent / "keyframes.json").read_text())
            if (
                len(keys) != s["keyframes"]
                or keys != sorted(set(keys))
                or keys[0] != 0
                or keys[-1] >= s["frames"]
            ):
                raise ValueError("Invalid keyframe log")
        latency = np.loadtxt(parent / "latency.csv", delimiter=",", skiprows=1)[:, 2]
        if len(latency) != s["frames"] or not np.allclose(
            np.percentile(latency, [50, 95, 99]), [s[f"push_latency_ms_p{p}"] for p in (50, 95, 99)]
        ):
            raise ValueError("Unexpected push latency")
        entry["push"] = latency.round(3).tolist()
    if "deadlines" in s:
        entry.update(trace(parent / "deadlines.csv", s))
    return entry


def validate_groups(rows: list[JsonObject]) -> None:
    for size in {r["frames"] for r in rows}:
        cohort = [r for r in rows if r["frames"] == size and "delay" not in r]
        if {r["native"] for r in cohort} != {True, False} or len(
            {(r["inputs"], r["shared_sha"]) for r in rows if r["frames"] == size}
        ) != 1:
            raise ValueError(
                "Require identical inputs, identical shared code and a dense control per hybrid cohort"
            )


def export(root: Path, output: Path, hybrid: bool = False, cpu_report: Path | None = None) -> None:
    cpu = cpu_report if cpu_report is not None else root / "tum_cpu"
    rows = []
    for group in ("batch", "paced"):
        bundle = root / f"l4-{group}" / "bundle"
        if (bundle / "done").read_text().strip() != "0":
            raise ValueError(f"Failed {group} bundle")
        for path in sorted((bundle / "artifacts").glob("*/*/results.json")):
            rows.append(read(path, group, cpu))
    native = [r for r in rows if r["stride"] == 1]
    if {("delay" in r) for r in native} != {True, False} or len({r["inputs"] for r in native}) != 1:
        raise ValueError("Require matching paced and unpaced native inputs")
    if hybrid:
        extra = []
        for group in ("matched", "control", "accum"):
            bundle = root / f"l4-{group}" / "bundle"
            if (bundle / "done").read_text().strip() != "0":
                raise ValueError(f"Failed {group} bundle")
            runs = [
                read(p, group, cpu) for p in sorted((bundle / "artifacts").glob("*/*/results.json"))
            ]
            # The initial dense full-route run failed. Use only the matched
            # 80-frame control there, then compare full runs after the fix.
            runs = [r for r in runs if (r["frames"] == 80) == (group == "matched")]
            if not runs:
                raise ValueError("Empty hybrid bundle")
            extra.extend(runs)
        validate_groups(extra)
        rows.extend(extra)
    payload = json.dumps(rows, allow_nan=False)
    with output.open("x") as stream:
        stream.write("const robot=" + payload + ";\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("reports"))
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument(
        "--cpu-report", type=Path, help="CPU benchmark directory (default ROOT/tum_cpu)"
    )
    args = parser.parse_args()
    export(args.root, args.output, args.hybrid, args.cpu_report)
