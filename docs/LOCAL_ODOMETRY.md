# Local odometry with independent mapping

Use the existing pipeline presets when the caller needs the learned frontend's live map corrections. For a local pose stream at the camera rate, select the new process explicitly. The default benchmark, in-process presets and native C ABI remain available. Both paths use the same model adapters, window mapping, evaluation and recording.

```mermaid
flowchart LR
    clock[Source time / EDF] --> decode[Native RGB decode]
    decode --> track[Local KLT and PnP]
    track -->|pose or loss| pub[Unix stream]
    pub --> listener[Live subscriber]
    listener -. optional .-> queue[Rust latest pose]
    track -->|one RGB key| slot[Shared memory]
    slot --> da3[Learned frontend]
    da3 -->|depth and K| slot
    slot -->|delayed geometry| track
    da3 --> map[Window mapper]
    map --> graph[Graph owner]
    graph --> disk[Async submap storage]
    graph --> export[Final corrected trajectory]
    pub --> export
    imu[IMU] --> filter[Fixed lag ESKF]
    fixes[Calibrated metric fixes] --> filter
```

## Boundaries

- The C++20 process owns the release clock, image decoding, feature tracks, pose and publication. Build with the optional `robotics-runtime` headers for EDF. The standalone build uses a steady clock. Both use one OpenCV thread. Linux can pin the process to a chosen CPU.
- One mapped 4 MiB slot carries **one outstanding** request. A control socket transfers ownership between processes. The mapper copies the request before replying. Images and depth arrays are bounded by slot size. This is a POSIX protocol between trusted processes on one host.
- The child caches pyramids, checks forward and reverse flow and estimates the next rigid motion against reprojected anchor depth. A failed solve gets one redetection attempt. Failure preserves the last valid state and publishes explicit loss. No repeated pose is inserted. Persistent visual loss may require reinitialization.
- The fixed policy requests a key by age. Adaptive refresh uses inliers, tracked fraction, image coverage, reprojection residual and three frames of predicted image travel. The default minimum is five frames and the nominal maximum is 16. A busy slot or invalid track can postpone a refresh. When decode finishes more than 18 ms after release, adaptive tracking caps features at 144 instead of 240.
- Bootstrap adds single-view synthetic warm-up when requested. The first decoded camera defines the identity origin. Motion still requires measured geometry. Starting at `c0bce46`, initial optical flow can overlap pending depth. Other policies wait for depth before the first publication.
- The Python parent serves keyframes using the existing SLAM system. Required mapping windows retain bounded backpressure. The resident backend caches dense submaps, serializes background saves and reuses trajectory contributions. The incremental option fixes a prefix and solves a moving suffix between periodic or loop-triggered global solves. It is an approximation. Disk failures propagate during submission or flush.
- Online output is local odometry. The final trajectory interpolates map-from-odometry translations and rotations between solved keys, holding the last correction after the final key. Interpolation uses later data. Never use corrected error to represent what the controller saw.
- Inject `DualPlan.on_pose` to receive index, original camera timestamp and pose or `None` on the reader thread. Keep callbacks short. A failed callback is reported after draining. A stalled reader that fills the socket fails the replay. Optional `slam_lab.streams.pose_channel.LatestPose` uses the sibling Rust wheel to bound a slower consumer to one record. Explicit loss overwrites a valid record. Expiration measures residence from receipt, independent of the camera's clock. This consumer was tested separately on the Mac.
- `slam_lab.delayed.LagFilter` wraps the 15-state filter for ordered, delayed **metric** positions with known covariance, optional lever arm and innovation gate. It splits the containing IMU interval, corrects and replays the bounded suffix. It rejects stale, future, duplicate or gapped input. Use a separate owner for corrections. The TUM monocular experiment does not inject unscaled camera estimates into this filter.

## Run on Linux

Use the isolated DA3 Python 3.14 environment and system OpenCV development libraries with video, calib3d and imgcodecs. For the L4 runs, TensorRT CU13 packages and bindings were 10.16.1.11. The optional scheduler revision was `ae2588566923b809151959c34ea5e6a2ae1dfa36`. The original Rust baseline used `robotics-core` native revision `371fdb0fa33d0849efecedf61e1ce09485b44727`. The public standalone build needs neither sibling.

```bash
uv sync --project environments/da3 --locked --extra gpu
sh native/build_lane.sh "$PWD/lane"
SLAM_LANE="$PWD/lane" uv run --project environments/da3 --no-sync src/slam_lab/solvers/da3/run.py -m pytest -q tests/test_dual.py
uv run --project environments/da3 --no-sync src/slam_lab/solvers/da3/run.py scripts/benchmark_tum.py --device cuda --warmup --stride 1 \
  --download --sequences freiburg1_xyz --max-frames 40 --batched-graph \
  --revision e08cab65ca0ec38e7826075418411ab90cab4da3 \
  --local-engine ./lane --local-policy adaptive --output reports/local-smoke
```

For the measured configuration, build with `RUNTIME_INCLUDE=../robotics-runtime/include sh native/build_lane.sh "$PWD/lane"`, install the pinned TensorRT packages as in `slam_lab.remote.worker`, and add `--trt-mlp`. Remove the frame cap for a full run and always choose a fresh output. Use separate processes per run. To reproduce isolated placement on the tested 12-vCPU VM only, prefix Python with `taskset -c 1-5,7-11` and use `--local-cpu 0 --local-policy bootstrap`. CPU 6 was CPU 0's sibling. Inspect allowed CPUs and topology first on other machines. This is affinity, without a scheduler guarantee.

Optional `--trt-graphs` captures only the four-view frontend feed-forward blocks during warm-up. Each capture has its own context and stable buffers. The runner checks parity and records replay counts. Other shapes go through the dynamic TensorRT implementation. This is not full-model TensorRT. See [NVIDIA's capture guidance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html).

For the sensor control, use `scripts/benchmark_rgbd_lane.py data/tum/rgbd_dataset_freiburg1_xyz reports/sensor-xyz --engine ./lane --intrinsics 517.3 516.5 318.6 255.3` with the same Python environment. It uses the most recent registered depth at or before the requested RGB frame, rejects depth older than 100 ms, records startup exclusions and runs without the learned mapper.

## What to measure

`native.csv` records release, wake-up, decode, publication, feature budget, last geometry index and health. `release.csv` spans scheduled release to publication. `subscriber.csv` additionally records reader arrival from the bootstrap experiment onward, before callback work. The two timestamps can miss different deadlines. `latency.csv` covers callback service time and excludes wake-up delay. Fixed failures count the union of loss and latency at least 1/30 s for every frame. The next-release metric uses the actual next timestamp and excludes the last frame. Throughput includes startup of the worker, pacing, mapping and drain. Loading, engine setup, synthetic warm-up and scoring are separate.

Run `scripts/compare_deadlines.py data/tum/rgbd_dataset_freiburg1_xyz reports/check old=OLD_SEQUENCE_DIR new=NEW_SEQUENCE_DIR` via Python. It checks full-route source digests, pose coverage, release traces and both alignments, and writes JSON and Plotly. Inspect `environment.json`, `results.json`, `profile/`, raw trajectories and key states alongside the plots. Use the existing offline W&B, MLflow and Plotly exporters after timing.

See [recorded measurements and handoff](GPU_PROGRESS.md#independent-local-odometry) for limitations and the next experiment.

## Reuse a target-specific engine

PR #74 adds local engine export and explicit replay. With `--trt-mlp`, append `--trt-tune --trt-save reports/device.engine` to build on the deployment GPU. Use an existing private parent directory and a new filename. This raises the TensorRT builder level from 2 to 5 and moves the profile optimum from 432 to 436 rows, the observed four-view shape at resolution 168. The dynamic range is unchanged. This is a tactic search. It can increase build time and does not guarantee lower latency.

Keep the SHA-256 printed in the saved run's `environment.json` with the GPU model, driver, TensorRT version and input dimensions. To reuse it on that device and stack, replace the two build options with `--trt-load reports/device.engine --trt-sha256 EXPECTED_DIGEST`. The runner checks the digest before deserialization and compares the loaded computation to the PyTorch layers before installing it. Only load engines you trust. A digest checks file identity, not provenance. Rebuild for another target. Model weights remain separate inputs.
