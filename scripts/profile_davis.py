"""Measure sensor ingestion only. No poses, GT, assumed motion or estimator."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from slam_lab.benchmark import sha256_file
from slam_lab.sensors import Events, Kind, replay
from slam_lab.streams.davis import Davis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sources = {
        p.name: sha256_file(p)
        for p in [
            *(args.data / f for f in ("events.txt", "calib.txt", "imu.txt")),
            Path(__file__),
            Path(__file__).resolve().parents[1] / "src/slam_lab/streams/davis.py",
            Path(__file__).resolve().parents[1] / "src/slam_lab/sensors.py",
        ]
    }
    start = time.perf_counter()
    data = Davis(args.data, np.eye(4))  # Coordinates are never transformed in this timing test.
    kinds: set[Kind] = {"imu", "events"}
    events = imu = batches = 0
    last = None
    for packet in replay(data.rig, {"imu": data.inertial(), "events": data.events()}, kinds, kinds):
        if last is not None and packet.stamp_ns < last:
            raise ValueError("Packet crosses an IMU observation")
        last = packet.stamp_ns
        if isinstance(packet.value, Events):
            events += len(packet.value.xy)
            batches += 1
            last += int(packet.value.offsets_ns[-1])
        else:
            imu += 1
    elapsed = time.perf_counter() - start
    result = dict(
        scope="DAVIS text decode, packet validation and merge only",
        events=events,
        imu=imu,
        event_batches=batches,
        seconds=elapsed,
        events_per_second=events / elapsed,
        sha256=sources,
    )
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result)


if __name__ == "__main__":
    main()
