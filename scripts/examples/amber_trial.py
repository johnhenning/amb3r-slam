"""Run one concurrent AmberApproach trial on local TUM images and trusted weights."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from slam_lab.adapters import DA3Model, TorchModel
from slam_lab.approaches import AmberApproach
from slam_lab.backend import SlamConfig
from slam_lab.benchmark import sha256_file
from slam_lab.experiments import run_experiment
from slam_lab.types import GeometryModel


def load(path: Path) -> GeometryModel:
    if path.is_dir():
        return DA3Model(str(path.resolve()), "cpu", 168)
    return TorchModel(path)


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
    files = [path / "config.json", path / "model.safetensors"] if path.is_dir() else [path]
    if not all(p.is_file() for p in files):
        parser.error("Provide local weights before running this example")
    hashes = {p.name: sha256_file(p) for p in files}
    frontend, backend = load(path), load(path)
    config = SlamConfig(window=12, stride=3)
    result = run_experiment(
        args.data,
        args.output,
        lambda output: AmberApproach(output, frontend, backend, config),
        approach="amb3r-slam",
        revision=args.revision,
        config={"execution_mode": "concurrent", "slam": asdict(config)},
        environment={"checkpoint_hashes": hashes, "device": "cpu"},
        max_frames=args.max_frames,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
