"""Exercise the installed SLAM Lab distribution and its CLI entry paths."""

import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import pytest


def test_package_names() -> None:
    import slam_lab

    package = distribution("slam-lab")
    assert package.version == slam_lab.__version__
    assert "sim" not in (package.metadata.get_all("Provides-Extra") or [])
    for requirement in package.requires or []:
        normalized = requirement.lower().replace("_", "-")
        assert not normalized.startswith(("robotics-sim", "robotics-viz", "depth-anything-3"))

    assert {e.name: e.value for e in package.entry_points if e.group == "console_scripts"} == {
        "slam-lab": "slam_lab.cli:main",
        "slam-baselines": "slam_lab.methods.baselines:main",
        "slam-da3": "slam_lab.solvers.da3.run:main",
    }
    assert not (Path(slam_lab.__file__).parent.parent / "amber_slam" / "__init__.py").exists()


@pytest.mark.parametrize("name", ["slam-lab", "slam_lab"])
def test_help(name: str) -> None:
    command = (
        [sys.executable, "-m", name] if "_" in name else [str(Path(sys.executable).with_name(name))]
    )
    result = subprocess.run([*command, "--help"], check=True, text=True, capture_output=True)
    assert "usage: slam-lab " in result.stdout
    assert "SLAM Lab" in result.stdout and "evaluate" in result.stdout


def test_base_imports_without_profiler() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["psutil"] = sys.modules["resource"] = None
from slam_lab.sensors import Packet
from slam_lab.gnss import GnssIns
assert Packet.__module__ == "slam_lab.sensors"
""",
        ],
        check=True,
    )
