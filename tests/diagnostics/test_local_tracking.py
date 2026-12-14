import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from slam_lab.backend import SlamConfig
from slam_lab.benchmark import run_tum_sequence
from slam_lab.diagnostics.experiment_tracking import export_run, trial_name
from slam_lab.local_tracking import export_local
from tests.support import OracleModel


@pytest.fixture
def replay(tmp_path: Path) -> Path:
    data = tmp_path / "xyz"
    data.mkdir()
    Image.new("RGB", (32, 32)).save(data / "frame.png")
    (data / "rgb.txt").write_text("".join(f"{i} frame.png\n" for i in range(8)))
    (data / "groundtruth.txt").write_text(
        "".join(f"{i} {i * 0.03} {0.02 * np.sin(i * 0.4)} 0 0 0 0 1\n" for i in range(8))
    )
    output = tmp_path / "trial-002/artifacts/replay/xyz"
    measured = run_tum_sequence(
        data,
        output,
        OracleModel(),
        OracleModel(),
        SlamConfig(window=6, stride=1, enable_loops=False, enable_long_context=False),
        stride=1,
        asynchronous=False,
        gpu=lambda: dict(gpu_power_w=10, gpu_used_mib=42, gpu_utilization_pct=20),
    )
    assert measured["metrics"]["corrected_se3"]["matched_poses"] == 8
    assert measured["statistics"]["device_energy_j_per_frame"] > 0
    assert trial_name(output) == "trial-002"
    (output.parent / "environment.json").write_text(json.dumps({"device": "fixture"}))
    return output


def test_dashboard_and_offline_export(replay: Path, tmp_path: Path) -> None:
    page = tmp_path / "trial.html"
    subprocess.run(
        [sys.executable, "scripts/report_interactive.py", str(replay), str(page)], check=True
    )
    html = page.read_text()
    assert "trial-002" in html and "Whole GPU during replay" in html
    receipt = export_run(replay, "fixture", mode="offline", output=tmp_path / "wandb")
    assert receipt["url"] is None


def test_synthetic_replay_export(replay: Path, tmp_path: Path) -> None:
    output = replay
    mlflow = pytest.importorskip("mlflow")
    store = tmp_path / "local"
    run_id = export_local(output, store)
    assert export_local(output, store) == run_id
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{store / 'runs.db'}")
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.metrics["resources/gpu_used_mib"] == 42
    assert run.data.params["device"] == "fixture"
    assert (
        run.data.params["pipeline.tracking"]
        == json.loads((output / "results.json").read_text())["pipeline"]["tracking"]
    )
    assert "trajectory.tum" in {p.path for p in client.list_artifacts(run_id)}
