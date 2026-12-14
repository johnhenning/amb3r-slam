# Comparing SLAM approaches

`slam_lab.experiments.run_experiment` is an additive, method-neutral Python API.
The existing AMB3R benchmark and its detailed stage/correction traces are unchanged.
Use this API for monocular RGB, TUM timestamps and Sim(3) evaluation. For asynchronous calibrated observations use run_sensors below. Both support in-process and offline subprocess execution.

Implement `SlamApproach`: `push(Frame)`, `finish() -> Trajectory`, `close()`.
The factory receives only an output path, not the dataset or ground truth.
Use original sampled timestamps and rigid camera-to-world poses. Omit lost poses;
coverage is reported. Never fill gaps using ground truth. Cleanup must be idempotent.
`finish` must drain all work before returning; `close` must also handle failure.
This is an API contract, not a sandbox against a malicious implementation.

The [concurrent AMB3R trial](../scripts/examples/amber_trial.py) preloads
separate frontend and backend models and records the local weight hashes.
From the repository root, use a trusted Torch checkpoint and an extracted
TUM sequence. The example below uses the [synthetic training smoke
test](../README.md) output to exercise eight samples. This tests wiring
only. Use trained weights and omit the frame cap for a full trial.

```sh
uv run --locked --extra benchmark --extra train python scripts/examples/amber_trial.py \
  --data data/tum/rgbd_dataset_freiburg1_xyz --output reports/trial-001 \
  --revision "$(git rev-parse HEAD)" --checkpoint runs/smoke_training/last.pt \
  --max-frames 8
```

For local DA3 weights, use the [DA3 dependency group](BENCHMARKS.md) and
pass its directory containing `config.json` and `model.safetensors` to
`--checkpoint`. The example runs both models on CPU.

Replace the factory to test another implementation; external model dependencies
belong in optional extras, not the core runtime. No second production SLAM method
is bundled yet. The test adapter is a lifecycle fixture, not an accuracy baseline.

## Command-line entry point

Expose a trusted `create(output: Path, config: dict) -> SlamApproach` callable in
your own installed module. It can preload model weights and construct an
`AmberApproach`, or return another implementation of the interface. Then run:

```bash
uv run --locked --extra benchmark python -m slam_lab.experiment_cli \
  --factory my_adapters:create --approach my-method --revision IMMUTABLE_SHA \
  --config method.json --environment machine.json \
  --data data/tum/rgbd_dataset_freiburg1_room --output reports/trial-001
```

`method.json` is a JSON object passed to the factory and recorded in results.
Use `execution_mode` in this object to distinguish sequential/concurrent trials.
The optional environment JSON should include checkpoint hashes, hardware and
dependency versions. Do not include secrets in either file: both are artifacts.
The supplied revision is recorded, not automatically verified against an external
implementation. Imports execute trusted Python code; never select an untrusted
factory. Use a new output directory and a fresh CLI process for each repeat.
Dataset/model downloads and hosted uploads are never implicitly requested by the
runner; a custom factory is responsible for its own setup behavior.

Factory construction is excluded from replay. RGB decode, pushes and final drain are included. Offline subprocess trials include loading inside finish and [measure the process tree](PROFILING.md). GPU memory is unavailable. Run one trial per fresh process, pin source and
checkpoint hashes, alternate method order, and repeat trials. Match input hashes,
hardware, sensor inputs, alignment and sampling before comparing results. Compare
accuracy alongside estimate coverage. Do not mix these setup-excluding timings
with the older AMB3R-specific runner, which includes SLAM state construction.

Results, resource traces, input hashes and environment metadata stay outside Git.
Export with `scripts/export_wandb.py reports/trial-001 --project amb3r-slam`;
offline is the default. Add `--mode online --entity YOUR_ENTITY` and provide
`WANDB_API_KEY` through the environment for upload. Never commit credentials.
The dashboard records approach/revision/protocol and accepts methods without
DA3 metadata, online trajectories or diagnostic images. Provide a separate online Trajectory only for causal estimates. The evaluator always scores the returned final trajectory.

## Calibrated packet replay

The original Frame API remains available. For heterogeneous streams use `sensors.Calibration`, `Packet` and `sensor_experiment.run_sensors`. Supply one ordered iterator per calibrated sensor, an explicit anchor ID for trajectory timestamps and coordinates, and sets of required and supported kinds. Sensor-to-body transforms are rigid in meters. Clocks use integer nanoseconds with a fixed additive offset. Ties prioritize IMU then sensor name. Packet ordering uses start times, so consumers of scans or event batches must respect internal offsets. Use a fixed local ENU origin for GNSS. The runner neither resamples nor fills gaps. Treat all arrays as immutable.

The factory receives only an output path and rig. The reference callback executes after close. Metric SE(3) is the default, with explicit Sim(3) for scale-ambiguous methods. RGBBridge converts a single RGB stream to the legacy interface. The new protocol hashes decoded observations and calibration, counts packets per sensor and reports gaps against anchor timestamps. A resumed estimate need not imply successful relocalization. Push latency is measured only for anchor packets. Timed work includes validation and hashing, unlike the legacy RGB route.

## LiDAR and object evaluation

`lidar_replay.deskew` uses estimated body motion knots, linear position and spherical orientation interpolation and sensor extrinsics to express a whole scan in its starting LiDAR coordinates. Supply offsets in nanoseconds. Extrapolation is rejected.

`uv run --locked scripts/import_lidar.py --method voxel-slam --estimate alidarState.txt --stage final --revision SHA --reference body-reference.tum --output reports/lidar-01` scores native estimates with SE(3). Use `--method 2fast2lamaa` for gp_map trajectory.csv. Reference and output must use the same body convention and seconds clock. The checked Voxel-SLAM writer emits 26 fields including time in seconds, position and xyzw. The 2Fast-2Lamaa gp_map writer emits a comma-separated header, integer nanoseconds and a rotation vector. These are saved-output integrations. They cannot infer process resources, map quality, coverage against all raw scans or whether a supplied trajectory has been corrected.

`association.association_scores` evaluates observation pair assignments independently of arbitrary object IDs. Unassigned observations reduce coverage and can count as missed pairs. `landmark_scores` measures one-to-one matches, missed/spurious landmarks and position RMSE under an explicit metric distance gate in a common frame. Do not align with the correspondences being scored.

## Classical RGB-D odometry

Use an extracted [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
Freiburg 1 sequence and the benchmark extra. Each command needs a fresh
output directory. The script uses no checkpoints and makes no downloads.

~~~sh
uv sync --locked --extra benchmark
OPENBLAS_NUM_THREADS=1 uv run --no-sync python scripts/benchmark_rgbd.py \
  --data data/tum/rgbd_dataset_freiburg1_xyz --output reports/rgbd-xyz
OPENBLAS_NUM_THREADS=1 uv run --no-sync python scripts/benchmark_rgbd.py \
  --data data/tum/rgbd_dataset_freiburg1_desk --output reports/rgbd-desk
~~~

The calibrated runner accepts a single `rgbd` stream. Send a
`Packet(sensor, rgb_ns, RGBD(image, depth, depth_ns))` with registered,
zero-skew pinhole RGB and floating optical depth in metres. Zero depth
marks missing data. Both times share the sensor clock. The replay script
pairs RGB and depth once within 20 ms using timestamps alone. It uses
Freiburg 1 intrinsics with no distortion correction and divides PNG depth
by 5,000. Poses use the RGB timestamp. Pairing can select later depth,
so unpaced throughput cannot establish camera deadlines.

The first textured pair with enough depth defines the camera origin.
Forward and backward Lucas–Kanade tracks must agree within one pixel.
The adapter lifts both endpoints to 3D, fits current-to-previous motion
with robust rigid alignment, then requires at least 15 and at least half
of valid matches within 5 cm. Missing poses stay absent. The previous
successful pair remains the anchor across gaps. No loop correction or
global relocalization is applied. Only the scorer opens ground truth,
after the tracker closes.

Two CPU trials per route on Apple M6, OpenCV 4.11.0, NumPy 1.26.4, one
OpenCV thread, in desk/xyz then xyz/desk order produced identical
trajectory hashes per sequence. The SE(3) alignment preserves metric
scale. RPE uses successive matched poses. Replay includes decoding,
validation, hashing, pushes and drain. Push latency excludes decoding.

| Sequence | Raw RGB / paired / poses / matched | ATE RMSE m | RPE m / deg | Replay FPS | Push p99 ms |
|---|---|---|---|---|---|
| fr1/xyz | 798 / 792 / 792 / 790 | 0.03639 | 0.00707 / 0.402 | 89.91, 98.91 | 4.65, 4.58 |
| fr1/desk | 613 / 573 / 573 / 573 | 0.05536 | 0.01361 / 0.577 | 88.05, 86.44 | 6.09, 6.03 |

Across the four trials, sampled peak RSS was 111.7–115.1 MiB and
mean process CPU was 93.4–100.2% of one core. A second rigid alignment
using SciPy on the same timestamp associations agreed with ATE within
1e-10 m. These are same-host observations on two sequences.

### Deterministic depth outages

Repeat either RGB-D command above with a fresh output directory and
`--drop-depth 3 --period 30`. This masks the first three depth frames
in every 30 associated pairs, including any partial final cycle. The
default width is zero. RGB and timestamps remain intact. Each held-out
depth image becomes all zeros in memory before the runner hashes it.

For each successfully scored run, `coverage.json` reports paired frames
with estimates, raw RGB frames with estimates, and raw RGB frames with
ground-truth matches to those estimates. Each view includes leading and
trailing losses, longest missing streak and maximum time between hits.
These measure gaps in pose availability. They do not establish formal
system observability. If too few matched poses remain for alignment,
the evaluator fails and no coverage report is produced.

One trial per setting on the two local sequences gave the following
SE(3)-aligned errors. The interval column measures time between poses.

| Route | Masked / paired | Poses / raw RGB | Scored | Max interval ms | ATE RMSE m |
|---|---|---|---|---|---|
| fr1/xyz | 0 / 792 | 792 / 798 | 790 | 68.0 | 0.03639 |
| fr1/xyz | 81 / 792 | 711 / 798 | 709 | 136.6 | 0.03138 |
| fr1/desk | 0 / 573 | 573 / 613 | 573 | 68.0 | 0.05536 |
| fr1/desk | 60 / 573 | 513 / 613 | 513 | 200.0 | 0.05998 |

Every unmasked pair produced a pose in these trials. The masked desk
trial missed the first 20 and last three raw RGB frames. The lower xyz
error covers fewer samples under a different alignment fit. It cannot
establish a tracking improvement.
