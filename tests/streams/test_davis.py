from pathlib import Path

import numpy as np
import pytest

from slam_lab.sensors import Events, Imu, Kind, replay
from slam_lab.streams.davis import Davis


def data(path: Path, events: str) -> Davis:
    (path / "calib.txt").write_text("100 101 120 90 0 0 0 0 0")
    (path / "imu.txt").write_text("0.1 1 2 3 4 5 6\n0.2 4 5 6 7 8 9\n")
    (path / "events.txt").write_text(events)
    return Davis(path, np.eye(4))


@pytest.mark.parametrize("block", [1, 2, 8])
def test_asynchronous_davis(tmp_path: Path, block: int) -> None:
    recording = data(tmp_path, "0.099999999 1 2 0\n0.1 2 2 1\n0.1 4 2 0\n0.200000001 3 4 1")
    kinds: set[Kind] = {"events", "imu"}
    merged = list(
        replay(
            recording.rig,
            {"events": recording.events(block), "imu": recording.inertial()},
            kinds,
            kinds,
        )
    )
    assert [p.stamp_ns for p in merged] == [99999999, 100000000, 100000000, 200000000, 200000001]
    imu = merged[1].value
    assert isinstance(imu, Imu)
    np.testing.assert_array_equal(imu.gyro, [4, 5, 6])
    events = merged[2].value
    assert isinstance(events, Events)
    np.testing.assert_array_equal(events.polarity, [1, -1])
    np.testing.assert_array_equal(events.offsets_ns, [0, 0])


@pytest.mark.parametrize("invalid", ["0 1 2 3", "0.2 1 2 0\n0.1 2 3 1", "0 1.5 2 1"])
def test_invalid_davis(tmp_path: Path, invalid: str) -> None:
    with pytest.raises(ValueError):
        list(data(tmp_path, invalid).events(1))
