# Simulation and recording

SLAM Lab reads and evaluates recorded trajectories independently.
The former `sim` extra, bundled libraries and `scripts/record_robotics.py`
have moved to the following projects.

| Component | New location |
|---|---|
| MuJoCo corridor and Humanoid-v5 fixtures | `robotics-sim` package `robotics_sim` |
| Rerun points, lines, poses and scalars | `robotics-viz` package `robotics_viz` |
| Headless recording and three-mode verification | `robotics-lab/examples/record_robotics.py` and `robotics-lab/tests/test_record_robotics.py` |

## Replaying a SLAM trial

If you already have access to the integration repositories, place
`robotics-lab` and `robotics-viz` beside `slam-lab`. From `robotics-lab`,
run the command below with a fresh output path and an existing trial.

```sh
uv run --locked --with ../robotics-viz --with ../slam-lab \
  examples/record_robotics.py replay reports/hybrid.rrd \
  --run ../slam-lab/reports/trial-001 --alignment sim3
uv run --locked --with ../robotics-viz rerun rrd verify reports/hybrid.rrd
```

The recorder reads `reference.tum`, `trajectory.tum` and optional
`trajectory_online.tum`. Time is relative to the first reference sample.
The default alignment is `none`. Use `se3` for a metric estimate or `sim3`
when scale is unknown. Both transformations use the whole matched trajectory.
These retrospective visualizations can connect points across missing estimates.

For the simulator examples, use the adjacent `robotics-sim` checkout in
place of `slam-lab` and select `corridor` or `humanoid` without `--run`
or `--alignment`. The integration project README covers all three modes.
Public SLAM benchmarks and [evaluation](APPROACHES.md) remain available
with the SLAM repository alone.
