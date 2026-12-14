"""Preview a paced campaign. Only --launch requests a Colab L4 runtime."""

import argparse
import json
from dataclasses import asdict

from slam_lab import remote


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--commit", help="Reviewed remote commit SHA for launch")
    parser.add_argument("--output", help="Fresh local output directory for launch")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    campaign = remote.Campaign(
        (
            remote.Replay("smoke", "paced", 40),
            remote.Replay("replay", "paced"),
            remote.Replay("repeat", "paced"),
        )
    )
    if not args.launch:
        print(json.dumps([asdict(trial) for trial in campaign.trials], indent=2))
        return
    if not args.commit or not args.output:
        parser.error("--launch requires --commit and --output")
    remote.main(
        ["--commit", args.commit, "--full", "--output", args.output, "--adc"],
        campaign=campaign,
    )


if __name__ == "__main__":
    main()
