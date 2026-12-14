# Swap SLAM methods

Use Python 3.14 from the SLAM Lab root. Start with a locally extracted TUM
Freiburg 1 sequence. Each invocation needs a fresh output path.

```sh
uv run --locked --extra benchmark slam-lab methods
DATA=data/tum/rgbd_dataset_freiburg1_xyz
uv run --locked --extra benchmark slam-lab replay --method rgbd --data "$DATA" --output reports/full-depth
uv run --locked --extra benchmark python -m slam_lab replay --plugin scripts.examples.range_plugin:provide --method near-field --data "$DATA" --output reports/near-field
```

The [example provider](../scripts/examples/range_plugin.py) rejects depths
beyond three metres before odometry. Pass a JSON file with a positive
`range_m` via `--config` to change the limit. Running the module from the
checkout lets Python import the example. Installed providers work through the
console script. Only use trusted modules, executables and checkpoints.
A provider runs Python with your permissions. No plugins are discovered
from a dataset or options file.

## Choose a protocol

| Method | Input profile | Default camera stride | Required local options |
| --- | --- | --- | --- |
| rgbd | tum-rgbd | 1 | none |
| amber | tum-rgb | 10 | checkpoint file (Torch) or directory (DA3) |
| vggt | tum-rgb | 10 | checkout, python |
| openvins | euroc-stereo-imu | 1 | checkout, binary |
| foundation-vio | euroc-mono-imu | 4 | checkout, python, checkpoint directory |
| mast3r-fusion | euroc-mono-imu | 2 | checkout with weights, python |

The catalog lists adapters even when external programs are unavailable.
Provision the pinned [EuRoC](EUROC.md) or [VGGT](VGGT_REPLAY.md) solver
first. Use a sequence directory containing mav0 for EuRoC. Its frame cap
applies before camera stride, retaining full-rate IMU and the bounding
sample. Allow at least ten sampled frames for FoundationVIO. TUM applies
stride before the cap. RGB-D requires registered Freiburg 1 pairs within
20 ms. Use explicit `--stride` and `--max-frames` for subset experiments.

For a local Torch file use the main project with both `--extra train` and
`--extra benchmark` on the replay command.

For cached DA3, save a JSON object with a `checkpoint` path in
`reports/amber.json`. Optional keys include `resolution`, `window`,
`stride` (best-frame selection group size) and `execution_mode` (concurrent or sequential).

```sh
uv run --locked --project environments/da3 src/slam_lab/solvers/da3/run.py -m slam_lab replay --method amber --config reports/amber.json --data "$DATA" --max-frames 8 --output reports/amber-smoke
```

## Implement a provider

1. Copy the example into an importable module. Return a frozen
   `slam_lab.methods.Method` from a zero-argument provider. Supply a unique
   name, immutable revision, input profile and factory. Declare required JSON
   keys in `requires` and optional checkpoint files through `assets`.
2. The factory receives a runtime output path, calibration rig and JSON
   options. Construct independent state for every run. For monocular TUM,
   the rig is absent and `push` receives RGB frames. Other profiles receive
   calibrated packets. Request EuRoC noise via `imu_noise=True`.
3. Return a world-from-camera `Trajectory` from `finish` with original
   camera timestamps in seconds and rigid 4-by-4 poses. Omit tracking
   losses. Drain pending work in finish and release resources in `close`,
   which also runs after a failed push. Reference poses load after close.
4. Register with `Registry.register` in application code or use the CLI
   flag above. `builtins()` returns an independent registry. Pass the result
   of `registry.get(name)` to `replay`. See [paired tests](../tests/test_plugins.py).
   New sensor protocols require a source and evaluation policy in the runner.

Compare results.json only across matching protocol, sensor kinds, input
manifest and ground-truth hashes. Check coverage and matched poses alongside
error. RGB uses Sim(3) alignment, which corrects scale. Calibrated replay uses
SE(3) and retains scale errors. Offline push latency measures staging only.
Use end-to-end throughput for those runs. Environment and results files
can include local paths and method options. Keep credentials out of configs.
