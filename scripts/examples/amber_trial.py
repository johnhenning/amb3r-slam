"""Run one concurrent AmberApproach trial on local TUM images and trusted weights."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from slam_lab.backend import SlamConfig
from slam_lab.benchmark import sha256_file
from slam_lab.experiments import run_experiment
from slam_lab.methods.local import amber, checkpoint_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Local .pt file or DA3 directory"
    )
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    path = args.checkpoint
    try:
        files = checkpoint_files(path)
    except ValueError as exc:
        parser.error(str(exc))
    hashes = {p.name: sha256_file(p) for p in files}
    config = SlamConfig(window=12, stride=3)
    options = {"checkpoint": str(path), "window": config.window, "stride": config.stride}
    result = run_experiment(
        args.data,
        args.output,
        lambda output: amber(output, None, options),
        approach="amb3r-slam",
        revision=args.revision,
        config={"execution_mode": "concurrent", "slam": asdict(config)},
        environment={"checkpoint_hashes": hashes, "device": "cpu"},
        max_frames=args.max_frames,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
