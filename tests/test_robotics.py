import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def test_changed_range_and_policy() -> None:
    sim = pytest.importorskip("robotics_sim")
    baseline = next(sim.corridor())
    changed = next(sim.corridor(changed=True))
    np.testing.assert_array_equal(baseline[1], changed[1])
    np.testing.assert_allclose(baseline[2][90], [8.9, 0, 0.6])
    np.testing.assert_allclose(changed[2][90], [5.7, 0, 0.6])
    frames = list(sim.humanoid(lambda _: np.zeros(17), steps=3))
    assert len(frames) == 4 and frames[0].seconds == 0
    assert frames[3].seconds > frames[2].seconds
    assert np.isfinite(frames[3].segments).all()
    assert not np.array_equal(frames[0].segments, frames[3].segments)
    with pytest.raises(ValueError, match="Invalid humanoid action"):
        list(sim.humanoid(lambda _: np.full(17, np.nan)))


@pytest.mark.parametrize("mode", ["humanoid", "corridor", "replay"])
def test_rrd(tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("robotics_viz")
    pytest.importorskip("robotics_sim")
    monkeypatch.setenv("RERUN_STRICT", "1")
    out = tmp_path / "trial.rrd"
    args = [sys.executable, "scripts/record_robotics.py", mode, str(out)]
    if mode == "replay":
        for name in ["reference", "trajectory", "trajectory_online"]:
            (tmp_path / f"{name}.tum").write_text("0 0 0 0 0 0 0 1\n1 0 1 0 0 0 0 1\n")
        args.extend(["--run", str(tmp_path)])
    subprocess.run(args, check=True)
    subprocess.run(
        [str(Path(sys.executable).with_name("rerun")), "rrd", "verify", str(out)], check=True
    )
    with pytest.raises(FileExistsError):
        from robotics_viz import record

        with record(out):
            pass
