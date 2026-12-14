"""Compare measured paced runs against the same images and original ground truth."""

import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from slam_lab.benchmark import sha256_file, tum_rgb_samples
from slam_lab.contracts import Array, JsonObject
from slam_lab.evaluation import evaluate, read_tum


def verify(directory: Path, source: Path, inputs: list[list[object]]) -> tuple[JsonObject, Array]:
    data = json.loads((directory / "results.json").read_text())
    times = np.array([float(str(row[0])) for row in inputs])
    if (
        data["sequence"] != source.name
        or data["sampled_frames"] != len(times)
        or sha256_file(source / "groundtruth.txt") != data["groundtruth_sha256"]
        or sha256_file(directory / "inputs.json") != data["input_manifest_sha256"]
        or json.loads((directory / "inputs.json").read_text()) != inputs
    ):
        raise ValueError(f"Different source data in {directory}")
    clock = np.loadtxt(directory / "release.csv", delimiter=",", skiprows=1, ndmin=2)
    if (
        clock.shape != (len(times), 3)
        or not np.isfinite(clock).all()
        or not np.allclose(clock[:, 0], times - times[0], atol=1.1e-9, rtol=0)
        or np.any(np.diff(clock, axis=1) < 0)
        or np.any(np.diff(clock[:, 2]) < 0)
    ):
        raise ValueError("Bad release trace")
    latency = (clock[:, 2] - clock[:, 0]) * 1000
    valid = np.ones(len(times), dtype=bool)
    if (directory / "native.csv").exists():
        rows = np.genfromtxt(
            directory / "native.csv", names=True, delimiter=",", dtype=None, encoding="utf8"
        )
        valid = rows["valid"].astype(bool)
        if not np.array_equal(rows["index"], np.arange(len(times))) or not np.allclose(
            (rows["ready_ns"] - rows["release_ns"]) * 1e-6, latency, rtol=0, atol=1e-6
        ):
            raise ValueError("Inconsistent native timings")
    stats = data["statistics"]
    missed = (latency >= 1000 / 30) | ~valid
    if stats.get("missed_30hz", missed.sum()) != missed.sum():
        raise ValueError("Fixed miss count mismatch")
    for label, filename in [("online", "trajectory_online.tum"), ("corrected", "trajectory.tum")]:
        stamps, _ = read_tum(directory / filename)
        if len(stamps) != valid.sum() or not np.allclose(stamps, times[valid], atol=1e-6, rtol=0):
            raise ValueError("Pose coverage mismatch")
        for mode in ("se3", "sim3"):
            metrics = evaluate(source / "groundtruth.txt", directory / filename, mode)
            recorded = data["metrics"][label if mode == "sim3" else label + "_se3"]
            for k in (
                "matched_poses",
                "ate_rmse_m",
                "rpe_translation_rmse_m",
                "rpe_rotation_rmse_deg",
            ):
                if not np.isclose(metrics[k], recorded[k], rtol=1e-5, atol=1e-6):
                    raise ValueError(f"Trajectory metric mismatch {k}")
    env = json.loads((directory.parent / "environment.json").read_text())
    report = {
        "frames": len(times),
        "loss": int((~valid).sum()),
        "misses": int(missed.sum()),
        "subscriber_misses": stats.get("subscriber_missed_30hz"),
        "p50": float(np.median(latency)),
        "p95": float(np.percentile(latency, 95)),
        "p99": float(np.percentile(latency, 99)),
        "max_ms": float(latency.max()),
        "fps": stats["end_to_end_fps"],
        "online_cm": data["metrics"]["online"]["ate_rmse_m"] * 100,
        "corrected_cm": data["metrics"]["corrected"]["ate_rmse_m"] * 100,
        "pipeline": data["pipeline"],
        "model": env["checkpoint_hashes"],
        "resolution": env["resolution"],
        "graph_replays": env.get("tensorrt", {})
        .get("graphs", {})
        .get("replays_excluding_probes", 0),
    }
    return report, latency


def compare(source: Path, output: Path, runs: dict[str, Path]) -> None:
    samples, _ = tum_rgb_samples(source, 1)
    inputs: list[list[object]] = [
        [t, p.relative_to(source).as_posix(), sha256_file(p)] for t, p in samples
    ]
    reports = {}
    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=["Publication latency per frame · ms", "Trajectory RMSE · cm, Sim(3)"],
        vertical_spacing=0.15,
    )
    for name, directory in runs.items():
        report, latency = verify(directory, source, inputs)
        reports[name] = report
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(samples)),
                y=latency,
                name=name,
                mode="lines",
                hovertemplate="%{x} · %{y:.2f} ms",
            ),
            row=1,
            col=1,
        )
    if (
        len({(json.dumps(s["model"], sort_keys=True), s["resolution"]) for s in reports.values()})
        != 1
    ):
        raise ValueError("Different weights or resolution")
    fig.add_hline(y=1000 / 30, line_dash="dash", annotation_text="30 Hz", row=1, col=1)
    for key, display in (("online_cm", "Online"), ("corrected_cm", "Corrected")):
        fig.add_trace(
            go.Bar(x=list(reports), y=[s[key] for s in reports.values()], name=display),
            row=2,
            col=1,
        )
    fig.update_layout(template="plotly_white", height=860, title=source.name, hovermode="x unified")
    output.mkdir(parents=True)
    (output / "scores.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    fig.write_html(output / "comparison.html", include_plotlyjs=True, config={"displaylogo": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("trials", nargs="+", metavar="NAME=DIRECTORY")
    args = parser.parse_args()
    paths = {name: Path(p) for name, p in (s.split("=", 1) for s in args.trials)}
    if len(paths) != len(args.trials):
        parser.error("Trial labels must be unique")
    compare(args.source, args.output, paths)
