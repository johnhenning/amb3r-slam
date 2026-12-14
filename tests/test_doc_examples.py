"""Exercise documentation commands locally without hardware or remote allocation."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from slam_lab.evaluation import write_tum


def invoke(name: str, *args: str) -> str:
    return subprocess.check_output(
        [sys.executable, f"scripts/examples/{name}.py", *args], text=True
    )


def test_preview_and_trial_options() -> None:
    plans = json.loads(invoke("releases"))
    assert [p["release"] for p in plans] == ["immediate", "python"]
    assert {p["tracking"] for p in plans} == {"dense"}
    campaign = json.loads(invoke("campaign"))
    assert [t["frames"] for t in campaign] == [40, None, None]
    assert [t["label"] for t in campaign] == ["smoke", "replay", "repeat"]
    assert "--checkpoint" in invoke("amber_trial", "--help")


def test_score_query_cli(tmp_path: Path) -> None:
    reference = tmp_path / "reference.tum"
    estimates = tmp_path / "estimates.tum"
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    write_tum(reference, [0, 1, 2], poses)
    poses[:, 0, 3] = 0.5
    write_tum(estimates, [0, 1, 2], poses)
    result = json.loads(invoke("score_query", str(reference), "--estimates", str(estimates)))
    assert result["translation_rmse_m"] == 0.5 and result["recall"] == 0
    loss = json.loads(invoke("score_query", str(reference), "--complete-loss"))
    assert loss["longest_outage_samples"] == 3 and loss["coverage"] == 0
