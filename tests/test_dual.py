"""Cross-process tests with real optical flow and injected geometry."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from slam_lab.backend import SlamConfig
from slam_lab.contracts import Array, RunStatistics
from slam_lab.evaluation import write_tum
from slam_lab.tracking.dual import DualPlan, correct, replay, run_dual_sequence, score
from tests.support import OracleModel

lane = pytest.mark.skipif("SLAM_LANE" not in os.environ, reason="Build native/build_lane.sh")


def sequence(root: Path) -> list[tuple[float, Path]]:
    image = np.random.default_rng(2).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    samples = []
    for i in range(9):
        path = root / f"frame {i}.png"
        assert cv2.imwrite(str(path), np.roll(image, (i % 3, 2 * i), axis=(0, 1)))
        samples.append((i / 30, path))
    return samples


def test_correction_and_miss_accounting(tmp_path: Path) -> None:
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    mapped = poses[[0, 2]].copy()
    mapped[1, 0, 3] = 2
    out = correct(poses, np.arange(4.0), np.array([0, 2]), mapped)
    np.testing.assert_allclose(out[:, 0, 3], [0, 1, 2, 2])
    rows = np.zeros(
        4, dtype=[(name, "i8") for name in ("release_ns", "start_ns", "ready_ns", "valid")]
    )
    rows["release_ns"] = rows["start_ns"] = np.arange(4) * 50_000_000
    rows["ready_ns"] = rows["release_ns"] + [33_333_334, 33_333_333, 5, 50_000_000]
    rows["valid"] = [1, 1, 0, 0]
    stats: RunStatistics = {"frames": 4}
    score(rows, tmp_path, stats)
    assert stats["missed_30hz"] == 3 and stats["warm_missed_30hz"] == 2
    assert stats["late_30hz"] == 2 and stats["missed_deadlines"] == 1
    assert stats["tracking_coverage"] == 0.5
    with pytest.raises(ValueError):
        DualPlan(Path("lane"), minimum=17)


@lane
def test_mapping_stall_and_cleanup(tmp_path: Path) -> None:
    samples = sequence(tmp_path)
    plan = DualPlan(Path(os.environ["SLAM_LANE"]), policy="fixed", interval=2, minimum=2)

    def provider(i: int, rgb: Array) -> tuple[Array, Array]:
        assert rgb.shape == (240, 320, 3)
        if i == 2:
            time.sleep(0.2)
        return np.full((32, 32), 3.0), np.array([[32, 0, 15.5], [0, 32, 15.5], [0, 0, 1.0]])

    packets, keys, rows = replay(plan, samples, tmp_path, provider)
    assert packets[:, 1].all() and packets[-1, 5] < 0
    assert keys[:2].tolist() == [0, 2]
    assert rows[3]["geometry"] == 0
    assert not rows[3]["submitted"]

    def fail(i: int, rgb: Array) -> tuple[Array, Array]:
        raise ValueError("geometry failed")

    with pytest.raises(ValueError, match="geometry failed"):
        replay(plan, samples, tmp_path, fail)


@lane
def test_end_to_end(tmp_path: Path) -> None:
    samples = sequence(tmp_path)
    (tmp_path / "rgb.txt").write_text(
        "".join(f"{t:.9f} {p.name.replace(' ', '_')}\n" for t, p in samples)
    )
    for _, p in samples:
        p.rename(p.with_name(p.name.replace(" ", "_")))
    poses = np.repeat(np.eye(4)[None], len(samples), axis=0)
    poses[:, 0, 3] = np.arange(len(samples)) * -0.02
    poses[:, 1, 3] = -0.012 * (np.arange(len(samples)) % 3)
    write_tum(tmp_path / "groundtruth.txt", np.arange(len(samples)) / 30, poses)
    output = tmp_path / "output"
    result = run_dual_sequence(
        tmp_path,
        output,
        OracleModel(),
        OracleModel(),
        SlamConfig(),
        plan=DualPlan(Path(os.environ["SLAM_LANE"]), interval=3, minimum=2),
    )
    assert result["statistics"]["lost_frames"] == 0
    assert result["metrics"]["online"]["matched_poses"] == len(samples)
    assert (output / "native.csv").exists()
    assert (output / "keys.tum").exists()


@lane
def test_rgbd_startup_and_causality(tmp_path: Path) -> None:
    samples = sequence(tmp_path)
    for _, p in samples:
        p.rename(p.with_name(p.name.replace(" ", "_")))
    (tmp_path / "rgb.txt").write_text(
        "".join(f"{t:.9f} frame_{i}.png\n" for i, (t, _) in enumerate(samples))
    )
    assert cv2.imwrite(str(tmp_path / "depth.png"), np.full((240, 320), 15000, np.uint16))
    (tmp_path / "depth.txt").write_text(
        "".join(f"{t - 0.001:.9f} depth.png\n" for t, _ in samples[1:])
    )
    poses = np.repeat(np.eye(4)[None], len(samples), axis=0)
    poses[:, 0, 3] = np.arange(len(samples)) * -0.02
    poses[:, 1, 3] = -0.012 * (np.arange(len(samples)) % 3)
    write_tum(tmp_path / "groundtruth.txt", np.arange(len(samples)) / 30, poses)
    output = tmp_path / "output"
    subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_rgbd_lane.py",
            str(tmp_path),
            str(output),
            "--engine",
            os.environ["SLAM_LANE"],
            "--intrinsics",
            "320",
            "320",
            "159.5",
            "119.5",
        ],
        check=True,
    )
    data = json.loads((output / "rgbd.json").read_text())
    assert data["startup_skipped"] == 1
    assert data["max_depth_age_ms"] == pytest.approx(1.0)
    assert data["statistics"]["frames"] == 8


@lane
def test_live_origin_before_depth_and_error_propagation(tmp_path: Path) -> None:
    from threading import Event

    samples = sequence(tmp_path)
    first = Event()
    received = []

    def observe(index: int, stamp: float, pose: Array | None) -> None:
        assert stamp == samples[index][0] and pose is not None
        received.append(index)
        first.set()
        if index == 2:
            raise ValueError("subscriber failed")

    def depth(i: int, image: Array) -> tuple[Array, Array]:
        assert first.wait(2)
        return np.full((32, 32), 3.0), np.array([[32, 0, 15.5], [0, 32, 15.5], [0, 0, 1.0]])

    plan = DualPlan(Path(os.environ["SLAM_LANE"]), policy="bootstrap", on_pose=observe)
    with pytest.raises(ValueError, match="subscriber failed"):
        replay(plan, samples, tmp_path, depth)
    assert received == [0, 1, 2]
