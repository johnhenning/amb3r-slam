"""Compose two replay policies and inspect their components without starting a trial."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from slam_lab.pipeline import PYTHON, Pipeline, flow, native_release
from slam_lab.tracking.hybrid import NativeTracker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracker", type=Path, help="Load trusted track.so and robotics_runtime")
    args = parser.parse_args()
    if args.tracker:
        tracker = NativeTracker(args.tracker)
        first = Pipeline(tracking=flow(tracker, 16), release=PYTHON)
        second = replace(first, release=native_release())
    else:
        first = Pipeline()
        second = replace(first, release=PYTHON)
    print(json.dumps([first.components(), second.components()], indent=2))


if __name__ == "__main__":
    main()
