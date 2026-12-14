"""Run a separately installed MASt3R-Fusion VI checkout on EuRoC."""

import argparse
import json
from itertools import islice
from pathlib import Path

from slam_lab.benchmark import sha256_file
from slam_lab.bridges.mast3r_fusion import Mast3rFusion
from slam_lab.sensor_experiment import run_sensors
from slam_lab.streams.euroc import Euroc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "output", "checkout", "python"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    data = Euroc(args.data, False, args.max_frames)
    checkpoint = args.checkout / "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
    result = run_sensors(
        args.output,
        data.rig,
        {"camera": islice(data.images(), 0, None, 2), "imu": data.inertial()},
        lambda path, rig: Mast3rFusion(path, rig, args.checkout, args.python),
        data.reference,
        anchor="camera",
        supported={"rgb", "imu"},
        required={"rgb", "imu"},
        sequence=args.data.name,
        approach="mast3r-fusion-vi",
        revision=Mast3rFusion.revision,
        config={"max_frames": args.max_frames, "sampling_stride": 2, "preset": "base_euroc"},
        environment={"checkpoint_hashes": {checkpoint.name: sha256_file(checkpoint)}},
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
