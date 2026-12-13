import json
import shutil
import subprocess
import sys
from pathlib import Path


def test_export_archived_trajectories_and_reject_inconsistent_metrics(tmp_path: Path) -> None:
    archive = "tum_cpu_2026-09-25"
    shutil.copytree(Path("reports") / archive, tmp_path / archive)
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
