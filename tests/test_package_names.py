"""Exercise installed command names and aliases used by existing callers."""

import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest


def test_package_names() -> None:
    import amber_slam
    import amber_slam.runtime
    import amber_slam.sensors
    import slam_lab.runtime
    import slam_lab.sensors

    assert version("slam-lab") == slam_lab.__version__ == amber_slam.__version__
    assert amber_slam.runtime is slam_lab.runtime
    assert amber_slam.sensors.Packet is slam_lab.sensors.Packet


@pytest.mark.parametrize("name", ["slam-lab", "amber", "slam_lab", "amber_slam"])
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
from amber_slam.sensors import Packet as OldPacket
assert Packet is OldPacket
""",
        ],
        check=True,
    )
