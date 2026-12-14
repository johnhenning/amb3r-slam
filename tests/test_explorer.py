import json
import subprocess
import sys
from pathlib import Path


def _cpu_fixture(root: Path) -> None:
    """Create two short non-collinear tracks with known zero error."""
    import numpy as np

    from slam_lab.evaluation import write_tum

    root.mkdir()
    env = dict(
        resolution=168,
        packages={},
        command="/root/private",
        checkpoint_hashes={
            "model.safetensors": "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf"
        },
    )
    (root / "environment.json").write_text(json.dumps(env))
    times = np.arange(4, dtype=float)
    poses = np.repeat(np.eye(4)[None], len(times), axis=0)
    poses[1:, :3, 3] = np.eye(3)
    for label in ("desk", "xyz"):
        folder = root / f"rgbd_dataset_freiburg1_{label}"
        folder.mkdir()
        for name in ("reference", "trajectory", "trajectory_online"):
            write_tum(folder / f"{name}.tum", times, poses)
        np.savetxt(
            folder / "latency.csv",
            np.column_stack((times, times, times + 1)),
            delimiter=",",
            header="index,time,latency",
        )
        result = dict(
            sequence=folder.name,
            sampling_stride=10,
            sampled_frames=4,
            max_frames=None,
            statistics={},
            source_rgb_frames=40,
            input_manifest_sha256="test",
            groundtruth_sha256="test",
            config={},
            metrics={
                name: {"ate_rmse_m": 0.0}
                for name in ("online", "corrected", "online_se3", "corrected_se3")
            },
        )
        (folder / "results.json").write_text(json.dumps(result))


def test_export_local_trajectories_and_reject_inconsistent_metrics(tmp_path: Path) -> None:
    archive = "tum_cpu"
    _cpu_fixture(tmp_path / archive)
    output = tmp_path / "data.js"
    command = [sys.executable, "scripts/export_explorer.py", str(output), "--root", str(tmp_path)]
    subprocess.run(command, check=True)
    data = output.read_text()
    trials = json.loads(data.removeprefix("const runs=").strip().removesuffix(";"))
    assert {r["seq"] for r in trials} == {"desk", "xyz"}
    assert all(
        len(r["ref"]) == len(r["se3"]["corrected"]["errors"]) == len(r["indices"]) for r in trials
    )
    assert "command" not in data and "/root/" not in data
    assert all(not r["gpu"] for r in trials)
    path = next((tmp_path / archive).glob("*/results.json"))
    metrics = json.loads(path.read_text())
    metrics["metrics"]["online"]["ate_rmse_m"] += 1
    path.write_text(json.dumps(metrics))
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode and "Saved ATE disagrees" in failed.stderr
    assert output.read_text() == data


def test_robotics_export_validates_slack(tmp_path: Path) -> None:
    import runpy

    import numpy as np
    import pytest

    from slam_lab.benchmark import deadline_metrics

    trace = runpy.run_path("scripts/export_robotics.py")["trace"]
    path = tmp_path / "deadlines.csv"
    stats = deadline_metrics(np.array([1.0, 1.25, 1.5]), np.array([0.03, 0.55, 0.61]), path)
    stats["frames"] = 3
    assert trace(path, stats) == {"budget": [250.0, 250.0], "delay": [30.0, 300.0, 110.0]}
    stats["missed_deadlines"] = 0
    with pytest.raises(ValueError, match="deadlines"):
        trace(path, stats)


def test_hybrid_export_requires_matching_dense_control() -> None:
    import runpy

    import pytest

    validate = runpy.run_path("scripts/export_robotics.py")["validate_groups"]
    trial = dict(frames=798, native=True, inputs="a", shared_sha="1")
    control = dict(trial, native=False)
    validate([trial, control])
    for invalid in [
        [trial],
        [trial, dict(control, shared_sha="2")],
        [trial, dict(control, inputs="b")],
        [trial, dict(control, delay=[1])],
    ]:
        with pytest.raises(ValueError, match="dense control"):
            validate(invalid)
