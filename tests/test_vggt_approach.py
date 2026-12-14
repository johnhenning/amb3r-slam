from pathlib import Path

import numpy as np
import pytest

from slam_lab.bridges.vggt_approach import parse_poses


def test_export_preserves_timestamps_and_coverage(tmp_path: Path) -> None:
    path = tmp_path / "poses.txt"
    path.write_text("0 0 0 0 0 0 0 1\n2 1 0 0 0 0 0 1\n2 2 0 0 0 0 0 1\n3 3 0 0 0 0 0 1\n")
    times = [1000.123456789, 1000.2, 1000.3, 1000.4]
    result = parse_poses(path, times)
    np.testing.assert_array_equal(result.timestamps, np.asarray(times)[[0, 2, 3]])
    np.testing.assert_allclose(result.poses[:, 0, 3], [0, 2, 3])


@pytest.mark.parametrize("bad_row", ["4 0 0 0 0 0 0 1", "1.5 0 0 0 0 0 0 1", "1 0 0 0 0 0 0 0"])
def test_rejects_invalid_export(tmp_path: Path, bad_row: str) -> None:
    path = tmp_path / "poses.txt"
    path.write_text("0 0 0 0 0 0 0 1\n2 0 0 0 0 0 0 1\n" + bad_row)
    with pytest.raises(ValueError):
        parse_poses(path, [1.0, 2.0, 3.0])


def test_headless_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from slam_lab.bridges.vggt_approach import VggtReplayApproach
    from slam_lab.types import Frame

    monkeypatch.setattr("slam_lab.bridges.vggt_approach.verify_checkout", lambda *_: None)
    (tmp_path / "vggt_slam").mkdir()
    (tmp_path / "vggt_slam/solver.py").write_text("class Solver: pass\n")
    (tmp_path / "main.py").write_text("""
import sys
from pathlib import Path
from vggt_slam.solver import Viewer, Solver
Viewer()
Solver().update_all_submap_vis()
assert '--skip_dense_log' in sys.argv and '--log_results' in sys.argv
assert sorted(p.name for p in Path(sys.argv[sys.argv.index('--image_folder')+1]).iterdir()) == [f'{i:09d}.png' for i in range(4)]
print('Total number of submaps in map 2')
print('Total number of loop closures in map 0')
Path(sys.argv[sys.argv.index('--log_path')+1]).write_text('0 0 0 0 0 0 0 1\\n2 0 1 0 0 0 0 1\\n3 1 2 3 0 0 0 1\\n')
""")
    method = VggtReplayApproach(tmp_path / "trial", tmp_path, Path(sys.executable))
    assert method.python == Path(sys.executable)
    for i in range(4):
        method.push(Frame(i, i + 0.25, np.zeros((5, 5, 3), np.uint8)))
    np.testing.assert_array_equal(method.finish().timestamps, [0.25, 2.25, 3.25])
    assert method.diagnostics == {"submaps": 2, "loop_closures": 0}
    with pytest.raises(RuntimeError):
        method.finish()
    method.close()
    method.close()


def test_child_failure(tmp_path: Path) -> None:
    import subprocess
    import sys

    from slam_lab.bridges.external import run_child

    with pytest.raises(subprocess.TimeoutExpired):
        run_child(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            tmp_path,
            tmp_path / "timeout",
            0.05,
        )
    with pytest.raises(subprocess.CalledProcessError):
        run_child(
            [sys.executable, "-c", "raise ValueError('failed')"], tmp_path, tmp_path / "error", 5
        )
    assert "failed" in (tmp_path / "error").read_text()


@pytest.mark.dataset
def test_pinned_projective_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real Submap, GraphMap and RQ export without loading a model."""
    import importlib
    import os
    import sys
    from unittest.mock import MagicMock

    from scipy.spatial.transform import Rotation

    from slam_lab.bridges.external import verify_checkout
    from slam_lab.bridges.vggt_approach import UPSTREAM_REVISION

    if "VGGT_CHECKOUT" not in os.environ:
        pytest.skip("Set VGGT_CHECKOUT for pinned exporter test")
    root = Path(os.environ["VGGT_CHECKOUT"])
    verify_checkout(root, UPSTREAM_REVISION)
    monkeypatch.syspath_prepend(str(root))
    for unused in ("open3d", "torchvision"):
        monkeypatch.setitem(sys.modules, unused, MagicMock())
    graph_map = importlib.import_module("vggt_slam.map").GraphMap()
    submap = importlib.import_module("vggt_slam.submap").Submap
    graph = MagicMock()
    motion = np.repeat(np.eye(4)[None], 4, axis=0)
    motion[:, :3, :3] = Rotation.from_rotvec([[0, 0, i * 0.3] for i in range(4)]).as_matrix()
    motion[:, 0, 3] = [0, 1, 2, 4]
    graph.get_homography.side_effect = motion.__getitem__
    for start, ids, loop in [(0, [0, 1], False), (2, [1, 3], False), (4, [0, 3], True)]:
        block = submap(start)
        block.set_lc_status(loop)
        block.set_frame_ids([f"{i:09d}.png" for i in ids])
        block.poses = motion[:2]
        block.proj_mats = [np.diag([500.0, 500.0, 1.0, 1.0])] * 2
        graph_map.add_submap(block)
    path = tmp_path / "export"
    graph_map.write_poses_to_file(str(path), graph)
    actual = parse_poses(path, [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(actual.poses, motion[[0, 2, 3]], atol=1e-7)


def test_vggt_cpu_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from slam_lab.bridges._vggt_cpu import solver_namespace
    from slam_lab.bridges.vggt_approach import create

    monkeypatch.setattr("slam_lab.bridges.vggt_approach.verify_checkout", lambda *_: None)
    model = tmp_path / "model"
    model.write_bytes(b"wrong model")
    config = dict(
        checkout=str(tmp_path),
        python=sys.executable,
        cpu_checkpoint=str(model),
        spark_checkout=str(tmp_path),
    )
    with pytest.raises(ValueError, match="max_loops"):
        create(tmp_path / "trial", dict(config))
    with pytest.raises(ValueError, match="checkpoint"):
        create(tmp_path / "trial", {**config, "max_loops": 0})
    monkeypatch.chdir(tmp_path)
    (tmp_path / "vggt_slam").mkdir()
    (tmp_path / "vggt_slam/solver.py").write_text("raise RuntimeError()")
    with pytest.raises(ValueError, match="solver source"):
        solver_namespace()


def test_candidate_is_not_a_verified_closure(tmp_path: Path) -> None:
    from slam_lab.bridges.vggt_approach import read_diagnostics

    log = tmp_path / "upstream.log"
    log.write_text(
        "\x1b[33mdetected_loops\x1b[0m [LoopMatch(similarity_score=0.7)]\n"
        "Loop closure image match ratio too low, skipping loop closure\n"
        "detected_loops [LoopMatch(similarity_score=0.4)]\n"
        "56 frames processed\n"
        "Total number of submaps in map 5\n"
        "Total number of loop closures in map 1\n"
    )
    assert read_diagnostics(log) == dict(
        keyframes=56, submaps=5, retrieval_candidates=2, rejected_by_match_ratio=1, loop_closures=1
    )


@pytest.mark.parametrize("level", [0, 6])
def test_lossless_spool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: int) -> None:
    import sys

    from PIL import Image

    from slam_lab.bridges.vggt_approach import create
    from slam_lab.types import Frame

    monkeypatch.setattr("slam_lab.bridges.vggt_approach.verify_checkout", lambda *_: None)
    config = dict(checkout=str(tmp_path), python=sys.executable, png_compression=level)
    method = create(tmp_path / "run", config)
    rgb = np.random.default_rng(0).integers(0, 256, (128, 128, 3), np.uint8)
    method.push(Frame(0, 0.0, rgb))
    method.close()
    with Image.open(method.images / "000000000.png") as image:
        np.testing.assert_array_equal(np.asarray(image), rgb)
    with pytest.raises(ValueError):
        create(tmp_path / "bad", dict(config, png_compression=10))
