"""Method registration and end-to-end replay through the public RGB interface."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from slam_lab.contracts import JsonObject
from slam_lab.experiments import Trajectory
from slam_lab.methods import Method, Registry, replay
from slam_lab.sensors import Rig
from slam_lab.types import Frame


@pytest.fixture
def sequence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Isolate these contract tests from process sampling permissions.
    monkeypatch.setattr("slam_lab.experiments.ReplayProfiler", MagicMock())
    data = tmp_path / "rgbd_dataset_freiburg1_fixture"
    data.mkdir()
    for i in range(9):
        Image.new("RGB", (8, 8), (i, 0, 0)).save(data / f"{i}.png")
    (data / "rgb.txt").write_text("".join(f"{10 + i} {i}.png\n" for i in range(9)))
    return data


def plugin(name: str, events: list[str], *, drift: float = 0, fail: bool = False) -> Method:
    class Tracker:
        def __init__(self) -> None:
            self.frames: list[Frame] = []

        def push(self, frame: Frame) -> None:
            events.append("push")
            assert frame.depth is frame.lidar is frame.intrinsics is None
            assert not hasattr(frame, "pose") and not hasattr(frame, "reference")
            if fail:
                raise RuntimeError("tracking failed")
            self.frames.append(frame)

        def finish(self) -> Trajectory:
            events.append("finish")
            assert [f.timestamp for f in self.frames] == [10, 12, 14, 16]
            x = np.array([float(f.rgb[0, 0, 0]) for f in self.frames])
            poses = np.repeat(np.eye(4)[None], len(x), axis=0)
            poses[:, 0, 3] = x
            poses[:, 1, 3] = x**2
            poses[-1, 0, 3] += drift
            return Trajectory(np.array([f.timestamp for f in self.frames]), poses)

        def close(self) -> None:
            events.append("close")
            if fail:
                raise ValueError("secondary cleanup failure")

    def factory(output: Path, rig: Rig | None, config: JsonObject) -> Tracker:
        assert rig is None and config == {"label": name}
        events.append("create")
        return Tracker()

    return Method(name, "fixture-v1", "tum-rgb", factory)


def test_two_rgb_methods_same_input(
    sequence: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = Registry()
    assert registry.describe() == []
    with pytest.raises(ValueError):
        registry.get("unknown")
    events: list[str] = []
    registry.register(plugin("pixel-track", events))
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register(plugin("pixel-track", events))
    monkeypatch.setattr(
        sys.modules[__name__],
        "provider",
        lambda: plugin("drift-track", events, drift=2),
        raising=False,
    )
    registry.load(f"{__name__}:provider")

    # Make reference data available only after the adapter has closed.
    reference = sequence / "groundtruth.txt"
    labels = "".join(f"{10 + i} {i} {i * i} 0 0 0 0 1\n" for i in range(9))
    from slam_lab.evaluation import read_tum

    def score_input(path: Path) -> tuple[np.ndarray, np.ndarray]:
        assert path == reference and events[-1] == "close"
        reference.write_text(labels)
        return read_tum(path)

    monkeypatch.setattr("slam_lab.experiments.read_tum", score_input)
    results = []
    for name in ("pixel-track", "drift-track"):
        events.clear()
        reference.unlink(missing_ok=True)
        result = replay(
            registry.get(name),
            sequence,
            tmp_path / name,
            config={"label": name},
            stride=2,
            max_frames=4,
        )
        assert events == ["create", "push", "push", "push", "push", "finish", "close"]
        assert result["approach"] == name and result["approach_revision"] == "fixture-v1"
        assert result["sampled_frames"] == 4 and result["estimate_fraction"] == 1
        results.append(result)
    a, b = results
    assert a["input_manifest_sha256"] == b["input_manifest_sha256"]
    assert a["groundtruth_sha256"] == b["groundtruth_sha256"]
    assert a["metrics"]["final"]["ate_rmse_m"] < 1e-8
    assert b["metrics"]["final"]["ate_rmse_m"] > 0.1


def test_plugin_failure_preserves_primary_error(sequence: Path, tmp_path: Path) -> None:
    events: list[str] = []
    output = tmp_path / "failed"
    method = plugin("broken-track", events, fail=True)
    with pytest.raises(RuntimeError, match="tracking failed") as error:
        replay(method, sequence, output, config={"label": "broken-track"}, stride=1)
    assert events == ["create", "push", "close"]
    assert "secondary cleanup failure" in error.value.__notes__[0]
    assert not (output / "results.json").exists()
