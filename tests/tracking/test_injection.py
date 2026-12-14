from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from PIL import Image

from slam_lab import pipeline as p
from slam_lab.backend import SlamConfig
from slam_lab.benchmark import run_tum_sequence
from slam_lab.diagnostics.profiling import ReplayProfiler
from slam_lab.runtime import SlamSystem
from slam_lab.tracking.hybrid import NativeTracker
from tests.support import OracleModel


def test_custom_dependencies(tmp_path: Path) -> None:
    Image.new("RGB", (32, 32)).save(tmp_path / "i.png")
    (tmp_path / "rgb.txt").write_text("".join(f"{i / 30} i.png\n" for i in range(8)))
    (tmp_path / "groundtruth.txt").write_text(
        "".join(f"{i / 30} {i * 0.03} {0.02 * np.sin(i * 0.4)} 0 0 0 0 1\n" for i in range(8))
    )
    events: list[str] = []

    def tracking(core: SlamSystem, profile: ReplayProfiler, stack: ExitStack) -> p.Session:
        events.append("open")
        stack.callback(events.append, "cleanup")
        return p.Session(core, lambda: events.append("drain"), lambda out: events.append("save"))

    def release(origin: float) -> p.Dispatch:
        events.append("bind")
        return p.IMMEDIATE.bind(origin)

    def deliver(
        paths: Sequence[Path],
        offsets: Sequence[int],
        dispatch: p.Dispatch,
        consume: p.Consume,
        origin: float,
    ) -> tuple[Sequence[p.Event], dict[str, int]]:
        events.append("deliver")
        return p.INLINE.deliver(paths, offsets, dispatch, consume, origin)

    plan = p.Pipeline(
        p.Tracking("custom", tracking),
        p.Release("fixture", release, paced=False),
        p.Ingress("images", deliver),
    )
    for trial in range(2):
        result = run_tum_sequence(
            tmp_path,
            tmp_path / str(trial),
            OracleModel(),
            OracleModel(),
            SlamConfig(window=6, stride=1),
            stride=1,
            pipeline=plan,
        )
        assert result["pipeline"] == dict(tracking="custom", release="fixture", ingress="images")
        assert result["statistics"]["frames"] == 8
    assert events == ["open", "bind", "deliver", "drain", "cleanup", "save"] * 2
    with pytest.raises(ValueError, match="Cannot mix"):
        run_tum_sequence(
            tmp_path,
            tmp_path / "bad",
            OracleModel(),
            OracleModel(),
            SlamConfig(),
            paced=True,
            pipeline=plan,
        )
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    ("name", "sparse", "paced", "native", "overlap", "flow", "rust"),
    [
        ("dense", False, False, False, False, False, False),
        ("paced", False, True, False, False, False, False),
        ("sparse", True, False, False, False, False, False),
        ("overlap", True, False, False, True, False, False),
        ("native-overlap", True, True, True, True, False, False),
        ("native-flow", True, True, True, True, True, False),
        ("native-flow-rust", True, True, True, True, True, True),
    ],
)
def test_legacy_resolution(
    name: str,
    sparse: bool,
    paced: bool,
    native: bool,
    overlap: bool,
    flow: bool,
    rust: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(p, "import_module", lambda module: SimpleNamespace(replay=None))
    tracker = cast(NativeTracker, object()) if sparse else None
    old = p.resolve(
        None,
        tracker,
        16,
        paced=paced,
        native_schedule=native,
        overlap_keys=overlap,
        async_flow=flow,
        rust_rgb=rust,
    )
    plan = p.PRESETS[name].build(tracker)
    assert old.components() == plan.components()
    assert old.release.paced == plan.release.paced == paced
    assert old.ingress is plan.ingress


def test_missing_bindings() -> None:
    with pytest.raises(ValueError, match="native-tracker"):
        p.PRESETS["native-flow-rust"].build()
    with pytest.raises(ValueError, match="Dense"):
        p.PRESETS["dense"].build(cast(NativeTracker, object()))
