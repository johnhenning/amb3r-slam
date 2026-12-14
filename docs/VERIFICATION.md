# Verification report

## Single root lockfile, 2026-12-14

On macOS arm64 with Python 3.14.10 and NumPy 2.5.5, the [DA3 smoke
test](../README.md#optional-depth-anything-3) produced a depth array of shape
`(2, 126, 168)` using random DA3-Small weights on CPU. The optional group
used the same OpenCV headless 4.11.0 package as the rest of SLAM Lab.
The all-extras install excluded DA3 and passed `uv pip check`. The suite
had 193 passes and 28 skips. Linux x86-64 dependency selection was checked
with a dry run. Checkpoint accuracy and CUDA execution remain untested here.

## Python 3.14 workspace migration

The Python 3.14.10 macOS workspace passed its locked all-extras suite
(158 passed, 28 skipped), synthetic training and ONNX export. The four
synthetic export outputs agreed with PyTorch within 0.000004 maximum
absolute error. This smoke test uses the exported input shape.

One CPU replay each on Freiburg 1 xyz and desk produced 792 and 573
poses with SE(3) ATE RMSE of 0.03639 m and 0.05536 m respectively.
These match the earlier [RGB-D baseline](APPROACHES.md#classical-rgb-d-odometry)
to the precision shown. This check covers the local sequences only.
At the time of this migration DA3 had a separate lock. No checkpoint, GPU or
external solver result is implied by the workspace checks. Native OpenCV
builds run in Linux CI because this Mac lacks the development headers.

## Multi-sensor validation, 2026-12-13

These observations refer to [the stacked changes](METHOD_ROADMAP.md). None of these trials establishes independent reproduction of a paper. Each trial ran in a fresh process on Linux x86-64, Xeon Platinum 8573C. Wall times include input handling, child startup and drain. Some runs shared host resources. No speed ranking follows from them. The Python model runs used Python 3.12.16, NumPy 1.26.4, torch 2.14.0 CPU, torchvision 0.29.0, GTSAM 4.3a2 and Open3D CPU 0.20.0 in an externally provisioned environment. C++ bridges were compiled with g++ C++17 and explicit local include and library paths, Eigen and Ceres 2.2. OpenVINS also used OpenCV 4.10. The portable build scripts require development packages discoverable via pkg-config.

| Trial | Alignment | Input → estimates → matches | ATE RMSE (m) | Replay seconds |
|---|---|---|---|---|
| OpenVINS, full V1_01_easy | SE(3) | 2912 → 2800 → 2781 | 0.064248 both | 137.45, 155.29 |
| FoundationVIO, 148-frame source prefix | SE(3) | 37 → 37 → 31 | 9.98022 | 66.85 |
| FoundationVIO, 292-frame source prefix | SE(3) | 73 → 73 → 67 | 84.65439 both | 90.28, 100.78 |
| Same prefix, wider bias priors | SE(3) | 73 → 73 → 67 | 0.13965 both | 95.87, 110.19 |
| FoundationVIO, 292 frames from frame 200 | SE(3) | 73 → 73 → 73 | 57.74014 | 92.77 |
| Same offset, wider bias priors | SE(3) | 73 → 73 → 73 | 0.16631 | 94.66 |
| VGGT-SLAM CPU, fr1/xyz stride 10 | Sim(3) | 5 → 5 → 5 | 0.006568 both | 151.20, 143.17 |
| 2Fast-2Lamaa scan odometry, synthetic | SE(3) | 20 → 20 → 20 | 0.026946, 0.026951 | 1.09, 1.05 |

- evo 1.38.3 independently recalculated translation APE RMSE on the library's one-to-one matches (20 ms tolerance). Values agreed to 1e-10 m across all 13 runs. This checks alignment and metric computation on shared associations.
- OpenVINS ingested 29,112 IMU records and missed the first 112 stereo timestamps. Both trajectory files had SHA-256 `520facddf2c0` (prefix). Compare coverage as well as error.
- FoundationVIO used every fourth cam0 image and the high-rate IMU. The initial upstream dependency check failed on missing janus and yielded no trajectory. After provisioning it, the original ScaRF priors showed severe drift. The paired 0.5 m/s² and 0.1 rad/s change was chosen after inspecting this sequence. Windows overlap and both priors change, so evidence is exploratory. The defaults remain unchanged. The [commands](EUROC.md) distinguish the sensor subsets.
- Each [VGGT replay](VGGT_REPLAY.md) built two submaps sharing one frame. The last overlap estimate was retained. Identical trajectory hashes on five images establish repeatability of this smoke test only. The [2Fast-2Lamaa runs](LIDAR.md) differed slightly even on identical synthetic inputs.
- [DAVIS ingestion](EVENTS.md) processed all 17,962,477 events and 59,638 IMU lines across 59,877 event batches in 13.36 and 14.06 seconds. The throughput excludes hashing. No trajectory was estimated.
- Post-replay W&B imports were offline. Plotly dashboards are separated by configuration, sensor set, source and input, with no cross-method speedup claim. Peak process-tree memory is sampled and can double-count shared pages. No GPU figures are available.

### Local checks

The full opt-in suite passed 90 tests with the TUM and EuRoC inputs, archived TUM report, native binaries, VGGT exporter and FoundationVIO loader configured. The two strict historical TUM equality checks initially differed at floating-point roundoff on this CPU. Replaying with OPENBLAS_CORETYPE=SKYLAKEX and single-threaded BLAS matched the archived results without changing test tolerances. Ordinary CI skips external fixtures when prerequisites are missing.

The locked train, export, benchmark and tracking environment passed Ruff lint and format checks. Pyrefly reported zero errors and 33 advisory warnings. Synthetic training completed eight steps and ONNX parity had a maximum absolute difference of 1.91e-6 across the output tensors.

## Archived AMB3R verification

Date: 2026-09-25. CPU-only development environment; CUDA unavailable.

### September validation

- This archived run used Python 3.12.14.
- All 160 Python functions have parameter and return annotations. Ruff `ANN`
  rules, lint and formatting checks pass. Pyrefly 1.3.1 reports zero errors in
  both the full DA3 environment and a clean fast-CI environment. Its 11 advisory
  warnings concern untyped SciPy dependencies and redundant integer conversions.
- **27 tests pass, none skipped** when the TUM dataset and report paths are set.
  Fast CI runs 21 offline tests and explicitly skips six external-data checks.
- Actual DA3-Small inference completed 80 sampled `freiburg1_xyz` frames and 62
  sampled `freiburg1_desk` frames. All matched ground truth. Corrected Sim(3) ATE
  RMSE: 0.1409 m / 0.2100 m; CPU end-to-end throughput: 0.274 / 0.376 FPS.
- Independent `evo` ATE agrees within 1e-8 m on both sequences. See the
  [reproduction instructions](BENCHMARKS.md). These are reduced-resolution,
  every-tenth-frame CPU baselines; no published-table parity is claimed.
- After typing changes, eight-step training again reached validation loss
  1.3953187, and ONNX parity passed (maximum absolute error 1.91e-6).

## Earlier smoke verification

- 16 pytest cases pass: transform round trips, known similarity recovery,
  metric-depth validation, graph cost reduction/gauge fixing, timestamp matching,
  ATE/RPE invariance, interpolation, synchronous/asynchronous streaming,
  span-2 edges, final-window flushing, worker failures, gradient/learning smoke,
  long-context edges, RGB-D scale, ICP, projection and loop verification.
- Ruff lint and formatting pass.
- Optional tiny model trained for eight steps on generated plane fixtures;
  validation loss at step 8: 1.3953. Resume to step 10 succeeded (1.3705).
  These numbers demonstrate execution only, not useful model quality.
- Owned-checkpoint streaming replay completed for eight frames.
- ONNX export checked structurally and compared on three random inputs.
  Largest absolute difference from PyTorch: 1.91e-6 (intrinsics).
- C++17 library/executable built with GCC and ONNX Runtime 1.30.0. Native ORT
  outputs exactly matched Python ORT golden outputs on the tested input.
- Actual DA3-Small pretrained checkpoint loaded; two-view CPU inference at
  56×56 succeeded with expected pose/depth/intrinsics shapes and reference order.
  This validates integration, not standard-resolution accuracy or throughput.
- Checkpoint-backed SLAM replay with DA3-Small in both roles completed eight
  frames, two submaps and one local graph edge at resolution 56 on CPU.
  The measured end-to-end rate was 2.37 FPS; it is a tiny synthetic smoke setup,
  not the Small/Giant configuration, a mobile benchmark or a real-time claim.

## Not established

- Published AMB3R-SLAM benchmark accuracy, nine-dataset protocol parity, dynamic
  scene quality and kilometer-scale memory/latency behavior.
- DA3-Giant full-resolution inference or GPU throughput on this environment.
- Exact DBoW2, AMB3R-VO solver and VidMap W-AUC reproduction.
- Production stereo/LiDAR performance, calibrated live camera hardware behavior,
  IMU fusion, failure recovery or real relocalization reliability.
- Distributed GPU training, full DA3 training, teacher-recipe parity or useful
  independently trained checkpoints.
- Export of DA3 pretrained weights; C++ geometry/graph port; iOS/Android apps,
  accelerator delegates, quantization, thermal or battery measurements.

## Tested development versions

Python 3.12; PyTorch 2.14.0; NumPy 2.3.5; SciPy 1.17.0;
OpenCV headless 5.0.0.93; ONNX 1.23.0; ONNX Runtime 1.30.0;
pytest 9.1.1; Ruff 0.16.9. This is a development snapshot, not a universal
platform lock. For the newer experimental NumPy override, use the
[DA3 launcher](../README.md#optional-depth-anything-3) with the root lockfile.


## Concurrent pipeline update

Validated on Python 3.12 using the locked development/train/export/benchmark
installation. Ruff lint/format and Pyrefly pass. The offline suite has **33 passing
tests**; **6 external-data/report tests are skipped** without their environment
variables. No pretrained TUM inference or GPU/mobile timing was rerun for this change.

New checks establish that tracking and next-window local mapping progress while
graph processing is explicitly blocked; outstanding work stays bounded with
backpressure; sequential and concurrent oracle trajectories/graph edges agree
across capacities 1–3; final tail mapping and idempotent shutdown work; mapping,
graph, and caller errors clean up both workers. Existing long-context, loop
verification, and RGB-D checks now run in both execution modes. These tests verify
orchestration correctness, not learned-model accuracy or hardware speedup.
