import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from slam_lab.benchmark import sha256_file
from slam_lab.evaluation import write_tum


def test_matching_support(tmp_path: Path) -> None:
    compare = runpy.run_path("scripts/compare_keyframes.py")["compare"]
    dense, sparse = tmp_path / "dense", tmp_path / "sparse"
    timestamps = np.arange(5.0)
    poses = np.repeat(np.eye(4)[None], 5, axis=0)
    poses[:, 0, 3] = timestamps
    poses[:, 1, 3] = timestamps**2
    for root, ids in [(dense, [0, 1, 2, 3, 4]), (sparse, [0, 2, 4])]:
        write_tum(root / "reference.tum", timestamps, poses)
        rgb = root / "inputs.json"
        rgb.write_text(json.dumps([[i, str(i), "abc"] for i in range(5)]))
        (root / "results.json").write_text(json.dumps(dict(input_manifest_sha256=sha256_file(rgb))))
        estimates = poses.copy()
        estimates[1, 0, 3] = 100
        write_tum(root / "trajectory.tum", timestamps[ids], estimates[ids])
    report = compare([dense, sparse])
    assert report["common_frames"] == [0, 2, 4]
    assert [r["estimate_fraction"] for r in report["runs"]] == [1, 0.6]
    assert report["runs"][0]["metrics"]["sim3"]["ate_rmse_m"] < 1e-8
    write_tum(sparse / "trajectory.tum", timestamps + 0.01, poses)
    with pytest.raises(ValueError, match="timeline"):
        compare([dense, sparse])
    write_tum(sparse / "trajectory.tum", timestamps, poses)
    (dense / "inputs.json").write_text("[]")
    with pytest.raises(ValueError, match="identical"):
        compare([sparse, dense])
