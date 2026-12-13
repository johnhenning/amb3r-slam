# Comparing SLAM approaches

`amber_slam.experiments.run_experiment` is an additive, method-neutral Python API.
The existing AMB3R benchmark and its detailed stage/correction traces are unchanged.
Use this API for monocular RGB, TUM timestamps and Sim(3) evaluation. For asynchronous calibrated observations use run_sensors below. Both support in-process and offline subprocess execution.

Implement `SlamApproach`: `push(Frame)`, `finish() -> Trajectory`, `close()`.
The factory receives only an output path, not the dataset or ground truth.
Use original sampled timestamps and rigid camera-to-world poses. Omit lost poses;
coverage is reported. Never fill gaps using ground truth. Cleanup must be idempotent.
`finish` must drain all work before returning; `close` must also handle failure.
This is an API contract, not a sandbox against a malicious implementation.

```python
from pathlib import Path
from amber_slam.approaches import AmberApproach
from amber_slam.experiments import run_experiment

# Preload frontend/backend models and config as in benchmark_tum.py.
run_experiment(
    Path("data/tum/rgbd_dataset_freiburg1_room"),
    Path("reports/trial-001"),
    lambda output: AmberApproach(output, frontend, backend, config),
    approach="amb3r-slam",
    revision="<immutable git SHA>",
    config={"execution_mode": "concurrent"},
    environment={"checkpoint_hashes": checkpoint_hashes},
)
```

Replace the factory to test another implementation; external model dependencies
belong in optional extras, not the core runtime. No second production SLAM method
is bundled yet. The test adapter is a lifecycle fixture, not an accuracy baseline.

## Command-line entry point

Expose a trusted `create(output: Path, config: dict) -> SlamApproach` callable in
your own installed module. It can preload model weights and construct an
`AmberApproach`, or return another implementation of the interface. Then run:

```bash
python -m amber_slam.experiment_cli \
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

`python scripts/import_lidar.py --method voxel-slam --estimate alidarState.txt --stage final --revision SHA --reference body-reference.tum --output reports/lidar-01` scores native estimates with SE(3). Use `--method 2fast2lamaa` for gp_map trajectory.csv. Reference and output must use the same body convention and seconds clock. The checked Voxel-SLAM writer emits 26 fields including time in seconds, position and xyzw. The 2Fast-2Lamaa gp_map writer emits a comma-separated header, integer nanoseconds and a rotation vector. These are saved-output integrations. They cannot infer process resources, map quality, coverage against all raw scans or whether a supplied trajectory has been corrected.

`association.association_scores` evaluates observation pair assignments independently of arbitrary object IDs. Unassigned observations reduce coverage and can count as missed pairs. `landmark_scores` measures one-to-one matches, missed/spurious landmarks and position RMSE under an explicit metric distance gate in a common frame. Do not align with the correspondences being scored.
