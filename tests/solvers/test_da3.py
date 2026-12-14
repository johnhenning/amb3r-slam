"""The packaged DA3 tools must stay discoverable without importing optional runtimes."""

import sys
from pathlib import Path

import pytest


def test_solver_modules_without_checkpoint_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ("torch", "depth_anything_3", "depth_anything_3.api"):
        monkeypatch.setitem(sys.modules, module, None)
    from slam_lab.solvers.da3 import run, smoke

    assert callable(smoke.main)
    monkeypatch.setattr(sys, "argv", [str(Path(run.__file__))])
    with pytest.raises(SystemExit, match="Expected a script"):
        run.main()
    monkeypatch.setattr(sys, "argv", ["slam-da3", "-m", "slam_lab.solvers.da3.smoke"])
    with pytest.raises(SystemExit, match="uv run --group da3"):
        run.main()
