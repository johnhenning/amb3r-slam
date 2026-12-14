"""UZH DAVIS240C text streams. Preserve simultaneous events and bound packet lookahead."""

from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import numpy as np

from ..contracts import Array
from ..sensors import Calibration, Events, Imu, Packet


def relative_ns(seconds: Array) -> Array:
    if not np.isfinite(seconds).all() or np.any(np.abs(seconds) >= 1e6):
        raise ValueError("Expected relative seconds")
    times = np.rint(seconds * 1e9).astype(np.int64)
    if np.any(np.diff(times) < 0):
        raise ValueError("Out-of-order observations")
    return times


class Davis:
    def __init__(self, root: Path, imu_from_camera: Array) -> None:
        self.root = root
        fx, fy, cx, cy, *distortion = np.loadtxt(root / "calib.txt")
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        self.rig = {
            "events": Calibration(
                "events", imu_from_camera, "davis", 0, k, (240, 180), distortion=tuple(distortion)
            ),
            "imu": Calibration("imu", np.eye(4), "davis", 0),
        }
        self.rows = np.loadtxt(root / "imu.txt", ndmin=2)
        self.times = relative_ns(self.rows[:, 0])
        if self.rows.shape[1] != 7 or not len(self.times) or np.any(np.diff(self.times) <= 0):
            raise ValueError("Malformed DAVIS IMU stream")

    def inertial(self) -> Iterator[Packet]:
        for t, row in zip(self.times, self.rows, strict=True):
            yield Packet("imu", int(t), Imu(row[4:7], row[1:4]))

    def events(self, block_rows: int = 65536) -> Iterator[Packet]:
        """Split at each IMU boundary. The IMU precedes all events tied with it."""
        if block_rows < 1:
            raise ValueError("Invalid block size")
        pending = np.empty((0, 4))
        last = None
        with (self.root / "events.txt").open("rb") as stream:
            while True:
                lines = list(islice(stream, block_rows))
                if lines:
                    rows = np.loadtxt(lines, ndmin=2)
                    if rows.shape[1] != 4:
                        raise ValueError("Malformed DAVIS events")
                    rows = np.concatenate((pending, rows))
                elif len(pending):
                    rows = pending
                else:
                    break
                times = relative_ns(rows[:, 0])
                if last is not None and times[0] <= last:
                    raise ValueError("Out-of-order DAVIS block")
                if (
                    not np.isin(rows[:, 3], [0, 1]).all()
                    or not np.equal(rows[:, 1:3], np.floor(rows[:, 1:3])).all()
                    or not np.isfinite(rows).all()
                ):
                    raise ValueError("Invalid DAVIS coordinates or polarity")
                # Hold back the final timestamp so a tie cannot span two packets.
                end = int(np.searchsorted(times, times[-1])) if lines else len(times)
                pending = rows[end:].copy()
                if not end:
                    if len(pending) > 1000000:
                        raise ValueError("Excessive simultaneous events")
                    continue
                last = times[end - 1]
                bins = np.searchsorted(self.times, times[:end], side="right")
                start = 0
                for stop in [*(np.flatnonzero(np.diff(bins)) + 1), end]:
                    group = rows[start:stop]
                    yield Packet(
                        "events",
                        int(times[start]),
                        Events(
                            group[:, 1:3].astype(np.int64),
                            (group[:, 3] * 2 - 1).astype(np.int8),
                            times[start:stop] - times[start],
                        ),
                    )
                    start = stop
                if not lines:
                    break
