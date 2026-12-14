"""Score saved query estimates in their original map frame."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from slam_lab.evaluation import read_tum
from slam_lab.experiments import Trajectory
from slam_lab.map_reuse import score_query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    estimates = parser.add_mutually_exclusive_group(required=True)
    estimates.add_argument("--estimates", type=Path)
    estimates.add_argument("--complete-loss", action="store_true")
    parser.add_argument("--translation-m", type=float, default=0.1)
    parser.add_argument("--rotation-deg", type=float, default=5)
    parser.add_argument("--consecutive", type=int, default=3)
    args = parser.parse_args()
    score = score_query(
        Trajectory(*read_tum(args.reference)),
        Trajectory(np.empty(0), np.empty((0, 4, 4)))
        if args.complete_loss
        else Trajectory(*read_tum(args.estimates)),
        translation_m=args.translation_m,
        rotation_deg=args.rotation_deg,
        consecutive=args.consecutive,
    )
    print(json.dumps(asdict(score), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
