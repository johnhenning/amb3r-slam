"""Refresh the private TUM explorer from trusted, completed L4 and local CPU reports."""

import argparse
import json
from pathlib import Path

import numpy as np

from slam_lab.benchmark import trajectory_diagnostics
from slam_lab.contracts import JsonObject
from slam_lab.diagnostics.experiment_tracking import resource_history
from slam_lab.evaluation import evaluate


def read_run(path: Path, trial: int) -> JsonObject:
    folder = path.parent
    result = json.loads(path.read_text())
    env = json.loads((folder.parent / "environment.json").read_text())
    gpu = trial > 0
    if (
        env.get("device", "cpu") != ("cuda" if gpu else "cpu")
        or (gpu and env["gpu"]["model"] != "NVIDIA L4")
        or env["resolution"] != 168
        or result["sampling_stride"] != 10
        or result["sequence"] not in ("rgbd_dataset_freiburg1_xyz", "rgbd_dataset_freiburg1_desk")
        or env["checkpoint_hashes"]["model.safetensors"]
        != "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf"
    ):
        raise ValueError(f"Unsupported explorer protocol at {path}")
    latency = np.loadtxt(folder / "latency.csv", delimiter=",", skiprows=1, ndmin=2)
    if (
        len(latency) != result["sampled_frames"]
        or not np.isfinite(latency).all()
        or not np.all(np.diff(latency[:, 1]) > 0)
    ):
        raise ValueError(f"Invalid latency trace at {path}")
    run: JsonObject = dict(
        seq=result["sequence"].split("_")[-1],
        cap=result["max_frames"],
        trial=trial,
        frames=len(latency),
        gpu=gpu,
        stats=result["statistics"],
        source=result["source_rgb_frames"],
        hash=result["input_manifest_sha256"],
        groundtruth=result["groundtruth_sha256"],
        lat=latency[:, 2].round(3).tolist(),
        times=(latency[:, 1] - latency[0, 1]).round(4).tolist(),
        hardware=env.get("gpu"),
        load=env.get("model_load_s"),
        warmup=env.get("warmup_s"),
        profile={},
        rev=env.get("checkpoint_revision"),
        config=result["config"],
        versions=env["packages"],
        p99=float(np.percentile(latency[:, 2], 99)),
    )
    if gpu:
        run["profile"] = json.loads((folder / "profile/summary.json").read_text())
        run["resources"] = [
            {k: round(v, 4) for k, v in row.items()}
            for row in resource_history(folder / "profile/samples.csv")
        ]
        run["commit"] = (folder.parents[1] / "commit").read_text().strip()
    for alg in ("sim3", "se3"):
        run[alg] = {}
        for label, filename in [
            ("online", "trajectory_online.tum"),
            ("corrected", "trajectory.tum"),
        ]:
            reference, estimate = folder / "reference.tum", folder / filename
            times, ref, pose, err = trajectory_diagnostics(reference, estimate, alignment=alg)
            metric = evaluate(reference, estimate, alg)
            key = label if alg == "sim3" else label + "_se3"
            if key in result["metrics"] and not np.isclose(
                metric["ate_rmse_m"], result["metrics"][key]["ate_rmse_m"], rtol=1e-7, atol=1e-9
            ):
                raise ValueError(f"Saved ATE disagrees with {estimate}")
            ids = np.abs(latency[:, 1, None] - times).argmin(axis=0)
            if (
                not np.allclose(latency[ids, 1], times, rtol=0, atol=1e-5)
                or run.get("indices", ids.tolist()) != ids.tolist()
            ):
                raise ValueError(f"Unmatched replay timestamps in {estimate}")
            run["indices"] = ids.tolist()
            run["ref"] = ref[:, :3, 3].round(6).tolist()
            run[alg][label] = dict(
                points=pose[:, :3, 3].round(6).tolist(),
                errors=err.round(6).tolist(),
                metrics=metric,
            )
    return run


def export(root: Path, output: Path, cpu_report: Path | None = None) -> None:
    runs = []
    for group in ("l4-xyz-full", "l4-desk-full", "l4-xyz-24", "l4-xyz-8"):
        for folder in sorted((root / group).glob("trial-*")):
            if (folder / "done").read_text().strip() != "0":
                continue
            (path,) = (folder / "artifacts/replay").glob("*/results.json")
            runs.append(read_run(path, int(folder.name.removeprefix("trial-"))))
    cpu = cpu_report if cpu_report is not None else root / "tum_cpu"
    paths = sorted(cpu.glob("*/results.json"))
    if cpu_report is not None and not paths:
        raise ValueError(f"No CPU results in {cpu}")
    for path in paths:
        runs.append(read_run(path, 0))
    for seq in ("xyz", "desk"):
        full = [r for r in runs if r["seq"] == seq and r["gpu"] and r["cap"] is None]
        for trial in full:
            for field in ("hash", "groundtruth", "config", "versions", "hardware", "commit"):
                if trial[field] != full[0][field]:
                    raise ValueError(f"Cannot aggregate mismatched {seq} trials ({field})")
    if not runs:
        raise ValueError("No verified trials")
    with output.open("x") as stream:
        stream.write(
            "const runs=" + json.dumps(runs, separators=(",", ":"), allow_nan=False) + ";\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("reports"))
    parser.add_argument(
        "--cpu-report", type=Path, help="CPU benchmark directory (default ROOT/tum_cpu)"
    )
    args = parser.parse_args()
    export(args.root, args.output, args.cpu_report)
