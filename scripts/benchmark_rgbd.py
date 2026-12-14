"""Replay one local TUM Freiburg 1 sequence without consulting reference poses during tracking."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from slam_lab.benchmark import sha256_file
from slam_lab.datasets import _list_file
from slam_lab.evaluation import associate, read_tum
from slam_lab.rgbd import RGBDOdometry
from slam_lab.sensor_experiment import run_sensors
from slam_lab.sensors import RGBD, Calibration, Packet


def packets(
    root: Path, pairs: list[tuple[tuple[float, str], tuple[float, str]]]
) -> Iterator[Packet]:
    for (t, image), (dt, depth) in pairs:
        rgb = cv2.imread(str(root / image), cv2.IMREAD_COLOR)
        z = cv2.imread(str(root / depth), cv2.IMREAD_UNCHANGED)
        if rgb is None or z is None or z.dtype != np.uint16:
            raise ValueError("Invalid TUM RGB or depth PNG")
        yield Packet(
            "camera",
            round(t * 1e9),
            RGBD(
                cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), z.astype(np.float32) / 5000, round(dt * 1e9)
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    directory = args.data
    if not directory.name.startswith("rgbd_dataset_freiburg1_"):
        parser.error("Expected a Freiburg 1 directory")
    images = _list_file(directory / "rgb.txt")
    depths = _list_file(directory / "depth.txt")
    ids, dids = associate(np.array([x[0] for x in images]), np.array([d[0] for d in depths]))
    pairs = [(images[i], depths[j]) for i, j in zip(ids, dids)]
    k = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
    root = Path(__file__).resolve().parents[1]
    result = run_sensors(
        args.output,
        {"camera": Calibration("rgbd", np.eye(4), "tum", 0, k, (640, 480))},
        {"camera": packets(directory, pairs)},
        lambda _, rig: RGBDOdometry(rig),
        lambda: read_tum(directory / "groundtruth.txt"),
        anchor="camera",
        supported={"rgbd"},
        required={"rgbd"},
        sequence=directory.name,
        approach="rgbd-lk-3d",
        revision=sha256_file(root / "src/slam_lab/rgbd.py"),
        config={
            "source_rgb": len(images),
            "source_depth": len(depths),
            "pair_tolerance_ms": 20,
            "units_per_meter": 5000,
        },
        environment={
            "opencv": cv2.__version__,
            "sources": {
                p.name: sha256_file(p)
                for p in [
                    *sorted((root / "src/slam_lab").glob("*.py")),
                    root / "uv.lock",
                    Path(__file__),
                ]
            },
        },
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
