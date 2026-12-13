"""Connect independent robotics libraries to Rerun without a display server."""

import argparse
from pathlib import Path

import numpy as np
from robotics_viz import Recording, record

from slam_lab.evaluation import align_trajectory, associate, read_tum

BLUE = (46, 149, 235)
GOLD = (245, 161, 61)
GREEN = (63, 202, 151)


def replay(log: Recording, folder: Path, alignment: str) -> None:
    tr, ref = read_tum(folder / "reference.tum")
    log.lines("reference", ref[None, :, :3, 3], 0.005, BLUE, static=True)
    for label, file, color in [
        ("final", "trajectory.tum", GREEN),
        ("online", "trajectory_online.tum", GOLD),
    ]:
        if label == "online" and not (folder / file).exists():
            continue
        ts, poses = read_tum(folder / file)
        i, j = associate(tr, ts)
        if not len(j):
            raise ValueError("No matched timestamps")
        _, transform = align_trajectory(poses[j], ref[i], alignment)
        aligned = np.stack([transform.pose(p) for p in poses])
        log.lines(label + "/path", aligned[None, :, :3, 3], 0.003, color, static=True)
        for t, p in zip(ts, aligned, strict=True):
            log.time(t - tr[0])
            log.pose(label + "/camera", p)
        for a, b in zip(i, j, strict=True):
            log.time(ts[b] - tr[0])
            log.scalar(label + "/error_m", float(np.linalg.norm(aligned[b, :3, 3] - ref[a, :3, 3])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["humanoid", "corridor", "replay"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--alignment", choices=["none", "se3", "sim3"], default="none")
    args = parser.parse_args()
    if args.mode == "replay" and args.run is None:
        parser.error("replay needs --run")
    with record(args.output) as log:
        if args.mode == "replay":
            replay(log, args.run, args.alignment)
            return
        from robotics_sim import corridor, humanoid

        if args.mode == "corridor":
            log.points(
                "map", np.vstack([hits for _, _, hits in corridor()]), BLUE, 0.01, static=True
            )
            for t, origin, hits in corridor(changed=True):
                log.time(t)
                log.points("sensor", origin[None], GREEN, 0.07)
                log.points("scan", hits, GOLD)
        else:
            for frame in humanoid(lambda _: np.zeros(17)):
                log.time(frame.seconds)
                log.lines("body", frame.segments, frame.radii, GREEN)
                log.points("joints", frame.segments[:, 0], GREEN)
                log.scalar("contacts", frame.contacts)
                log.scalar("torso_height_m", float(frame.segments[0, :, 2].mean()))


if __name__ == "__main__":
    main()
