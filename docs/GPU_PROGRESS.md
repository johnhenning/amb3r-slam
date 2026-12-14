# GPU handoff · 2026-12-13

The Mac mini controls Colab CLI 0.8.1. Keychain OAuth returned -25308.
Google Cloud Application Default Credentials (ADC) subsequently worked for
session discovery, quota, L4 provisioning and SSH. Use --adc on the controller
for this account, including recovery. The default remains Colab OAuth.
An L4 CUDA tensor probe passed with 23,659,151,360 bytes of device memory,
driver 580.82.07, CUDA 13.0 and PyTorch 2.14.0+cu130. No CLI credentials
or keychain changes are needed while ADC is valid.

## Ledger

- Merged [#29](https://github.com/johnhenning/slam-lab/pull/29) after Mac tests
  and Linux CI. Five original profiler failures resolved. Mac baseline after
  this fix was 87 passed and 10 external tests skipped.
- Merged [#30](https://github.com/johnhenning/slam-lab/pull/30) adds CUDA DA3
  replay, process-tree sampling, NVML traces, energy, SE(3), p99, W&B and
  Plotly. Linux CI passed. Telemetry fixtures are unit checks.
- Merged #31–33 for the controller, local tracking and ADC. Local shell tests cover
  disconnect after launch, failure logs, resume and teardown. Live SSH and
  CUDA tensor execution passed. Independent reproduction remains open.
- Remaining native fixture gaps are OpenVINS with EuRoC and 2Fast-2Lamaa. See
  [verification](VERIFICATION.md) for historical CPU evidence only.

## First live run

Check `colab --auth=adc sessions` and `colab --auth=adc usage`.
If ADC is missing, use the account owner’s Google consent flow in Terminal.

~~~sh
gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
~~~

Keep credentials outside the repository and out of trial logs. The Colab
SSH bridge permits one active connection. To read progress during a trial
use `colab --auth=adc download -s NAME /content/.slam-lab/ID/artifacts/trial.log reports/progress.log`.
Get NAME and ID from the session and token fields in pending.json.

Use Python 3.14 and uv for the controller. The remote worker installs the
`da3` group from the root lockfile. Run from the matching controller revision. Only
use trusted commits already pushed to GitHub. Remote Git reads public source
without forwarding Mac credentials. Use a new local group for each plan.

~~~sh
uv sync --locked --extra benchmark
rev=$(git rev-parse HEAD)
uv run --no-sync python -m slam_lab.remote --adc --commit "$rev" --output reports/l4-xyz-8
~~~

The default is an L4 and eight sampled xyz frames. If unavailable after
successful sign-in, pass --gpu T4 and a new output. No premium accelerators
are accepted. For an existing Linux NVIDIA machine use --host with a
configured OpenSSH destination. Required tools include Bash, GNU timeout,
git, tar, nvidia-smi and python3 with pip. The runner installs uv 0.13.6
and a locked Python environment under a unique remote .slam-lab directory.
The host's ~/.cache/slam-lab holds shared TUM and HF data. Caches on disposable
VMs disappear at teardown. Keep one job per host. Persistent hosts retain
working directories for manual inspection.

Inspect trial-001/artifacts for hardware, driver, storage, dependencies,
commit, lock hash, CUDA tensor probe, logs and replay files. A two-view
DA3 warm-up precedes scored inference. This is the reduced Small/Small
protocol described in [profiling](PROFILING.md). Validate trajectories,
coverage and correction counts before extending to --frames 24, then
--full --repeats 3 on xyz and --sequence freiburg1_desk. Full here means
stride ten over the entire route. Each trial starts a fresh Python process.
Use separate output roots for different caps. Rerun the same plan to skip
completed trials. Preserve failed attempt folders outside comparisons.

Transient SSH failures retry the same attempt. The worker has a 30-minute
default timeout including setup. Completed trials and failure logs transfer
before stop. If transfer retries are exhausted, pending.json identifies the
remaining session. Immediately rerun the same command with --recover once the
worker finishes. Recovery fetches without relaunching and stops the session.
If the VM has vanished, archive the plan and start a new group. If recovery
is impossible, check `colab --auth=adc sessions` and promptly release the named runtime
with `colab --auth=adc stop -s NAME`. A hard controller crash can also require manual
cleanup. No remote data survives release.

## Upstream and next gates

Checked the pinned [DA3 code](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/LICENSE)
and [Small card](https://huggingface.co/depth-anything/DA3-SMALL/blob/e08cab65ca0ec38e7826075418411ab90cab4da3/README.md)
for Apache 2.0. Next verify all retrieval dependencies and weights for
[VGGT-SLAM](VGGT_REPLAY.md) (pinned solver BSD-2-Clause), then full EuRoC
[FoundationVIO](EUROC.md) (GPLv3) with the upstream initialization baseline
kept separate. MASt3R-Fusion remains on hold pending affirmative terms for
code and weights. No root LICENSE file was found at the pinned revision.
Do not use the CPU no-loops path as evidence of CUDA retrieval.

## Follow-up validation on the Mac

[Controller PR #31](https://github.com/johnhenning/slam-lab/pull/31) passed
Linux CI. It merged after #30. The stack/local-tracking branch
adds optional MLflow SQLite support and fixes trial labels in W&B and Plotly.
An eight-frame synthetic replay using oracle geometry and injected telemetry
tested the dashboard, offline W&B, local MLflow artifacts and repeat import.
There was no GPU or pretrained inference in this check.

With Python 3.12, the locked train, export, benchmark, tracking, gpu and
mlflow extras, Ruff lint and format passed, Pyrefly reported zero errors,
and ordinary pytest had 96 passes and 10 external skips. The optional MLflow
client produced a SQLAlchemy deprecation warning. The extended run below
had 102 passes, two failures and two skips on arm64.

~~~sh
TUM_DATA_ROOT=$PWD/data/tum AMBER_BENCHMARK_REPORT=$PWD/reports/tum_cpu \
VGGT_CHECKOUT=$PWD/data/upstream/vggt FOUNDATIONVIO_CHECKOUT=$PWD/data/upstream/fvio \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync --with pandas==2.3.3 \
  --with evo==1.38.3 python -m pytest -q -rs
~~~

Both checksum-verified TUM archives and pinned upstream checkouts are cached
under ignored data/ on this Mac. Real input tests, the pinned VGGT pose
exporter, FoundationVIO loader and both evo cross-checks passed. The exact
archived metric dictionary checks failed on both routes. Comparing all
floating fields across both online and corrected evaluations yielded a
maximum absolute difference of 8.89e-16 or less. Leave historical artifacts
and tolerances unchanged. Recheck on x86-64 Linux using the BLAS settings
in VERIFICATION.md. OpenVINS and 2Fast-2Lamaa native fixtures remain skipped.
This host lacks pkg-config and the native builds.

### Later upstream runs

The pinned VGGT main.py requests model.pt from a moving main URL. Prestage
[the pinned file](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9)
in the Torch Hub checkpoint cache. Its reported SHA-256 is
`d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0`.
The model card lists CC BY-NC 4.0. Keep the 16-frame submap, overlap one,
one loop, disparity 50 and retrieval threshold 0.95 baseline. The separate
[SALAD fork](https://github.com/Dominic101/salad/tree/33ca9c0ca1e10cbb21efc0d6a5fcb6d45688e42d)
has GPLv3 code. Verify dino_salad.ckpt origin, terms and digest before use.
The pinned FoundationVIO scarf.yaml selects
[DA3NESTED-GIANT-LARGE-1.1](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1/tree/b2359bdf726fb44ef62acca04d629dcf158053e7)
(CC BY-NC 4.0), reported model.safetensors SHA-256
`8ebe871a022ed58d2fc8fdfb2ebdb31d57b60fe39611c849095851a7b7c6020c`.
At this stage only registry metadata was checked. Later L4 runs verified both downloads.

## First live smoke · Colab CLI 0.8.1

The Mac used --adc throughout the session. The L4 started with 236 GiB
available on the working filesystem. On remote commit
`d96e7ca6dc8b45a267162c28074174b9744f1f85`, the CUDA matrix check,
both synthetic DA3 warm-ups and eight sampled TUM xyz frames completed.
All eight estimates matched. One submap and zero graph edges give no
loop-closure evidence. Local raw results are in reports/l4-xyz-8/trial-001.
The SSH archive arrived before confirmed teardown. The Plotly recheck,
offline W&B export and local MLflow import succeeded. No hosted upload.
The first probe and this short motion segment are integration checks only.

## Full sampled L4 routes · 2026-12-13

The controller used the ADC option in [#33](https://github.com/johnhenning/slam-lab/pull/33).
Remote replay used the same commit as the first smoke test. A fresh second
L4 handled a 24-frame xyz check and then the full sampled sequences in
xyz/desk, desk/xyz, xyz/desk order. Each trial used a fresh process, Torch
seed zero, two threads, Small in both roles, resolution 168, stride ten,
window 12, view stride three and concurrent execution with two pending windows.
The short check matched all 24 sampled poses. Sim(3) ATE rose from 0.0875 m
online to 0.1234 m corrected for that prefix. Keep it distinct from full routes.

Local evidence lives under reports/l4-xyz-full and reports/l4-desk-full.
Use the snapshot exporter in [#34](https://github.com/johnhenning/slam-lab/pull/34)
to regenerate the private Site data. The Site contains measured summaries
and aligned samples. Retain original TUM trajectories for evaluation.

Three completed full-route trials each matched all sampled frames. Values
below are per-route medians. ATE uses independently aligned Sim(3) poses.
Energy covers the whole GPU. P95 is push wall time, not sensor latency.

| Route | Frames | Online / corrected ATE m | FPS | P95 ms | GPU % | Peak MiB | J/frame |
|---|---:|---|---:|---:|---:|---:|---:|
| xyz | 80 | 0.1585 / 0.1376 | 1.157 | 3091 | 1.54 | 1478 | 25.88 |
| desk | 62 | 0.2475 / 0.1942 | 2.136 | 1527 | 2.09 | 1468 | 13.90 |

Archived CPU corrected ATE was 0.1409 and 0.2100 m respectively. Input
and reference hashes and SLAM settings matched. Software, scheduling and
hardware differed. No causal speedup attribution follows. Graph optimization
spans totaled a median 57.1 s on xyz and 20.65 s on desk. They overlap
tracking. Neither replay kept up with the roughly 3 Hz sampled input.
The L4 was released after retrieval. W&B remains offline. No paper
reproduction. Next compare optimizer cost and per-frame deadline misses
on paired replays. Then validate the VGGT CUDA retrieval chain.

## Robotics timing · experimental

[PR #36](https://github.com/johnhenning/slam-lab/pull/36) added --batched-graph.
The scalar path remains the default. On Colab L4, commit
`2a52615fc11583822e5ac2edafaa38a5a17aead6`, fresh processes ran batched
xyz, batched desk, scalar desk, scalar xyz, batched xyz, batched desk.
They shared a VM, isolated environment, CPU limits, pinned DA3, two-view
warm-ups, stride ten, input hashes and settings except graph implementation.
All estimates matched the reference. The one scalar run per route in this
session is a descriptive baseline. The two batched trials bracket it.

| Route | Source s | Scalar replay s | Batched replay s | Batched real-time factor | Corrected Sim(3) ATE m, scalar → batched |
|---|---:|---:|---|---|---|
| xyz | 26.34 | 67.75 | 16.37, 16.58 | 1.61, 1.59 | 0.1376 → 0.1344, 0.1344 |
| desk | 20.34 | 28.35 | 10.80, 11.03 | 1.88, 1.84 | 0.1942 → 0.1970, 0.1863 |

On xyz, graph optimization wall sums fell from 55.97 s to 4.41 and 4.34 s.
The first optimized run still had 410 ms p95 push latency. Stages overlap.
Treat the full trajectory as corrected offline and use the online pose
deadline trace to assess responsiveness. The first batched xyz run's
frontend reconstruction median alone was 75 ms. Test sparse inter-frame
tracking and lower-frequency mapping separately before drawing conclusions
about native-rate performance.

## Hybrid tracking · Colab L4, 2026-12-13

See [hybrid setup](HYBRID.md) for the protocol. PRs #40–43 add the C++
tracker, optional TensorRT DINO MLPs, overlap and controller options.
PR #44 exports matched cohorts. PR #45 constrains the correction rotation
to SO(3). PR #46 requests FP32 accumulation on FP16 GEMM inputs.

The same L4 processed 798 consecutive RGB images over 26.572 seconds on
TUM fr1 xyz. DA3-Small, size 168, stride one, two CPU math threads,
seed zero, batched graph, two-view warm-up and fresh processes. Input
manifest SHA-256 `19c771ac56c736b2faf971ac1dcfed142456c991f71a782a74c060b4bf9e27e9`.
The dense control used d528df3. The hybrid used d618d48, changing only the
optional TensorRT module and its test. All other package source digests
match. Trial order was dense, hybrid TRT, hybrid PyTorch, hybrid TRT and
paced hybrid TRT. All hybrids use overlap with an interval of 16. Keys
depend on sparse tracking success and worker timing.

| Trial | FPS | Push p50 / p95 / p99 ms | Online / corrected ATE m | Online RPE m | Late |
|---|---:|---:|---:|---:|---:|
| Dense | 1.45 | 131.2 / 3444.5 / 4058.9 | 0.1726 / 0.1603 | 0.0290 | — |
| TRT 2 | 39.72 | 6.8 / 16.7 / 105.8 | 0.1486 / 0.1409 | 0.0224 | — |
| TRT paced | 29.08 | 6.6 / 24.5 / 93.0 | 0.1355 / 0.1217 | 0.0296 | 314/797 |
| TRT 1 | 39.66 | 6.9 / 18.2 / 91.7 | 0.1491 / 0.1405 | 0.0224 | — |
| PyTorch hybrid | 38.09 | 6.8 / 41.8 / 167.9 | 0.1472 / 0.1586 | 0.0274 | — |

Dense replay spent 417.4 s in backpressure waits across 198 submaps.
Both unpaced TensorRT hybrid trials processed 61 keys. In paced hybrid
replay, median / p95 / p99 pose delay was 20.3 / 233.6 / 357.2 ms, measured
from scheduled release. Median key push took 61.4 ms versus 6.4 ms on
other frames. Of 41 late streaks, 23 began on keys. The longest streak
spanned 30 frames. Capacity exceeded 30 FPS while deadlines remained
unreliable. This is a replay experiment, not a live-control validation.

Push excludes image decoding. Throughput includes decoding and final drain.
Paced FPS includes sensor waits. The last image has no next deadline.
ATE and consecutive-pose translation RPE are Sim(3)-aligned RMSE on
796 matched poses. Two images lack a ground-truth match within 20 ms.
Only the two unpaced TRT trials repeat. Treat the control and PyTorch
results as descriptive. Sparse mapping changes the graph size and time
span. Avoid attributing the whole throughput difference to TensorRT.

### Failure history and handoff

- The initial sparse prototype produced extreme translations on two
  frames. Rechecking the refined PnP support and limiting relative motion
  replaced those estimates with learned recovery. A synthetic C++ check
  covers the divergent pose. Do not use h40 or h41 as baselines.
- Before #45, dense replay failed during a delayed correction after
  logging frame 241. Graph node scales were finite. A synthetic sequence
  reproduced numerical overflow from repeatedly composing rotations
  with small nonorthogonality. The rigid update completed the full route
  with no scale retries. This is evidence for the fix, not a proof of
  the original failure mechanism.
- An engine build failed the synthetic pointwise check on 6/41856 values.
  Three builds passed after #46 with unchanged tolerances. Pre-fix results
  for 80 matched frames remain separate from the final full-route cohort.
- Local bundles under reports/l4-control and reports/l4-accum contain the
  full measured comparison. reports/l4-matched contains earlier prefix and
  synchronous trials. reports/l4-overlap and reports/l4-rigid include failed
  attempts. Preserve failure logs. Export using scripts/export_robotics.py
  with --hybrid and a fresh output path. Machine-local logs are ignored.
- Next measure sparse recovery latency and queue delays on other sequences
  before choosing robot settings. See the subsequent CUDA trials below. Neither live robot performance nor independent paper
  reproduction has been established.

## CUDA follow-up and robotics handoff · 2026-12-13

- #48 retired the legacy compatibility package and console command.
  The supported import is slam_lab and the command is slam-lab.
- #49–52 added upstream diagnostics, the CUDA runner, faster lossless
  staging and common-timestamp comparison. [VGGT results](VGGT_REPLAY.md)
  include three seeded full routes on L4 with retrieval and graph loop
  closure. The xyz repeats were byte-identical. The desk trial is single.
  Check reports/l4-vxyz1, l4-vdesk1 and l4-vxyz2 under reports on the Mac.
- #53 records [map reuse](MAP_REUSE.md). #54 adds [two independent
  packages](SIMULATION.md). The Mac suite with sim installed passed 127
  tests with 14 skips. Rerun verified reports/hybrid.rrd, corridor.rrd
  and humanoid.rrd. Separate Python 3.12 wheel installs produced a 181-ray
  scan and a verified RRD without slam-lab or the other wheel installed.
  No viewer rendering or robot actuation was tested.
  #55 describes the proposed [system architecture](ROBOTICS_ARCHITECTURE.md).
- All recent GPU runs have local raw bundles, offline W&B, MLflow and
  interactive reports. The final ADC usage check showed zero active
  assignments and 0.00 units/hour. No independent reproduction claimed.

### FoundationVIO · completed replay, failed accuracy

On slam-lab 0c343aec8c7d0cb6902e7839f87f4a0011de44c3, run the
[EuRoC procedure](EUROC.md) with the nested giant checkpoint pinned
above, FoundationVIO a4148a6c6769a4cd16be3ab8908cf34939ec1f89 and DA3
3d835ec1a5802d64a8b8b15f817a1ab54809bfe4. The Mac holds the actual
protocol.sh under reports/l4-foundation plus bundle/artifacts with software
freeze, digests, trial YAML, raw predictions, solver logs, telemetry and
metrics. Used an isolated uv Python 3.11 environment with PyTorch 2.3.1,
CUDA 12.1, GTSAM 4.3a2 and NumPy 1.26.4. The pinned loader tests passed
and two synthetic inputs returned finite poses before real replay.

V1_01_easy uses stride four and high-rate IMU. Preserve batch size ten,
overlap one and ScaRF bias priors. Caps precede sampling. Loops enabled
indicates configuration only. Each row is one descriptive trial.
Wall time includes staging, child startup, loading and final export.

| Source cap | Loops | Input / output / matched | Wall s | FPS | SE(3) ATE m | SE(3) RPE m | Sim(3) ATE m | Peak MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 292 | off | 73 / 73 / 67 | 69.50 | 1.05 | 75.02 | 4.88 | 0.246 | 14974 |
| 724 | on | 181 / 181 / 175 | 103.33 | 1.75 | 654.67 | 16.71 | 0.643 | 15348 |
| full | on | 728 / 721 / 715 | 440.15 | 1.65 | 22544.85 | 126.64 | 1.777 | 15368 |

Local trajectory rescoring confirmed these RMSEs. The full run logged
three iSAM2 update failures with underconstrained variables despite exit
zero. The earlier prefixes already drifted without that log message.
The full trajectory is unusable. Sim(3) fitting hides severe scale error.
The 292-frame [CPU results](VERIFICATION.md) also drifted with DA3-Small.
Model and hardware both changed. Avoid interpreting this as a speedup.

Next flag solver errors explicitly in the adapter, verify IMU axes, units,
gravity and time offsets, then repeat matched prefixes with one bias
prior changed at a time. Hold out a separate sequence. MASt3R-Fusion
still requires license clarification before running. Prioritize the
closed-loop corridor fixture for broader robotics work.

## L4 deadline follow-up, 2026-12-13

Merged #58–62 in order. See [the component API](HYBRID.md) for the seven
presets and per-trial providers. The default remains the original dense
implementation. Chained flow and the Rust RGB mailbox are opt-in. The
Mac suite with the local scheduler and Rust wheel at #62 passed 146 tests
and skipped 17. CI separately exercises the system OpenCV library, training
and ONNX export. No change to the model checkpoint or uv lock.

### Two exploratory comparisons

One Colab L4, driver 580.82.07, CUDA 13.0, PyTorch 2.14.0+cu130 and
TensorRT 10.16.1.11. TUM fr1/xyz at stride one, seed zero, DA3-Small
resolution 168, MLP acceleration, key interval 16, batched graph,
asynchronous backend, C++ release at original timestamps. Each series
started with a 40-frame smoke, then four fresh processes in ABBA order.
Every full trial returned 798 online and corrected poses. Ground truth
matched 796. Sim(3) alignment is fitted separately for each trajectory.
Fixed misses use release to online pose greater than or equal to 1/30 s,
including frame zero, backlog and the final pose. The 797 next-release
deadlines use the actual camera intervals. Replay FPS includes drain.
Model loading and warm-up were measured separately.

| SLAM commit | Arm | Fixed misses / 798 | Next misses / 797 | p95 ms | Online ATE cm | Corrected ATE cm |
| --- | --- | --- | --- | --- | --- | --- |
| 7ad5cee | Direct overlap | 310, 299 | 302, 297 | 268, 230 | 13.6, 13.5 | 12.1, 12.1 |
| 7ad5cee | Async flow | 260, 265 | 263, 265 | 166, 172 | 14.2, 15.8 | 15.1, 15.6 |
| 2fc14f5 | Direct overlap | 299, 293 | 300, 294 | 207, 233 | 12.8, 13.6 | 12.6, 12.1 |
| 2fc14f5 | Async flow + Rust | 212, 207 | 210, 207 | 148, 163 | 14.2, 14.1 | 13.9, 14.5 |

The Rust path delivered all frames, with nine and ten full-queue retries.
25 and 28 learned recoveries blocked the caller. Recovery or pending
measurement waits coincided with the start of 24/42 and 23/39 late
streaks. This is a temporal association. GPU utilization was sampled,
and the timing of competing work and key selection varied. Avoid
attributing a cross-series difference to the programming language.
These runs fail the 30 Hz requirement and corrected ATE regressed.

Mac-only raw bundles, offline tracking, independent score logs and
interactive reports live under `reports/l4-async1` and `reports/l4-rust1`.
Both were retrieved and verified before releasing the L4. These are
engineering measurements on one route, without independent reproduction.

The follow-up protocol at `72f04f2` compares all three named presets
in forward and reverse order on one allocation. See robotics-lab's
`examples/colab_matrix.py` and `examples/score_presets.py` for the pinned
cross-repository setup and scoring. The corresponding Mac trial root is
`reports/l4-injection1`. Keep shared-resource measurements separate
from kernel timings. Next test earlier anchor requests driven by geometric
support and evaluate the trade-off on a held-out route, with the same
coverage and accuracy checks. No hard real-time guarantee.


## Independent local odometry

The new [process architecture and replay commands](LOCAL_ODOMETRY.md) sit alongside all original presets. Merged after Mac checks and Linux CI in dependency order, #64–66 added resident mapping, native tracking and the process bridge. #67 added the sensor control, #68 graph replay, #69 live delivery, #70 delayed inertial corrections, #71 comparison tools, #72 first-flow overlap and #73 optional Rust downstream delivery. All implementation PRs retained the existing defaults.

### 2026-12-13 L4 campaign

One Colab L4, driver 580.82.07, CUDA 13.0, PyTorch 2.14.0+cu130, TensorRT 10.16.1.11, Python 3.12.3, 23,659,151,360 bytes VRAM and about 236 GiB free on arrival. The Mac mini used Colab ADC and SSH. All 21 invocations including three 40-frame smokes were retrieved locally before termination. Remaining assignments were zero. Balance changed from 595.42 to 594.78 units. No premium GPU.

The 18 complete trials used seed 0, DA3-Small revision `e08cab65ca0ec38e7826075418411ab90cab4da3`, resolution 168, batched graph, two library threads, original timestamps, stride one and RGB only. Each replay ran in a fresh process. Scores were checked against Mac RGB hashes, source ground truth and saved trajectories in both SE(3) and Sim(3). All runs emitted one estimate per input. This is a rescore of the same trials. Independent reproduction remains open.

Misses include frame zero and the last frame, with 33.333… ms measured from release. Rx counts failures through receipt, where instrumented. Latencies in ms are release to native publication for the process architecture and release to the returned pose for the Rust-assisted legacy path. Errors in cm are separately aligned Sim(3) trajectory RMSE. FPS includes pacing and drain. J/frame is a sampled whole-device estimate.

| Route | Configuration | Misses | Next | Rx | p50 | p95 | p99 | Online | Corrected | FPS | J/frame |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| xyz | Rust 1 | 226/798 | 227 | — | 18.81 | 170.45 | 239.31 | 14.93 | 14.08 | 29.24 | 1.08 |
| xyz | Rust 2 | 211/798 | 211 | — | 18.26 | 158.86 | 226.87 | 14.65 | 13.68 | 29.08 | 1.12 |
| xyz | Adaptive 1 | 7/798 | 7 | — | 15.16 | 23.61 | 28.95 | 13.87 | 11.97 | 28.76 | 1.16 |
| xyz | Adaptive 2 | 6/798 | 7 | — | 15.15 | 24.48 | 31.45 | 14.51 | 11.96 | 29.11 | 1.17 |
| xyz | Fixed | 7/798 | 7 | — | 14.64 | 19.46 | 27.42 | 13.15 | 13.62 | 29.24 | 1.12 |
| xyz | Incremental | 4/798 | 6 | — | 15.09 | 24.22 | 28.08 | 10.65 | 13.90 | 28.62 | 1.23 |
| desk | Adaptive | 4/613 | 5 | — | 15.80 | 23.62 | 27.69 | 34.35 | 17.14 | 29.03 | 1.19 |
| desk | Rust | 330/613 | 334 | — | 44.27 | 272.98 | 380.95 | 27.21 | 18.69 | 28.90 | 1.18 |
| xyz | Graphs 1 | 2/798 | 2 | 2 | 14.75 | 17.82 | 21.52 | 13.72 | 14.80 | 29.04 | 1.24 |
| xyz | Graphs 2 | 1/798 | 1 | 1 | 14.69 | 17.62 | 21.45 | 15.18 | 12.48 | 29.19 | 1.25 |
| xyz | Isolated 1 | 2/798 | 2 | 2 | 14.63 | 17.71 | 20.75 | 11.03 | 13.01 | 28.78 | 1.25 |
| xyz | Isolated 2 | 2/798 | 2 | 3 | 14.74 | 17.77 | 20.08 | 11.71 | 12.49 | 28.88 | 1.27 |
| desk | Graphs | 1/613 | 0 | 1 | 14.99 | 18.56 | 21.13 | 30.82 | 16.53 | 28.99 | 1.26 |
| desk | Isolated | 2/613 | 2 | 2 | 15.09 | 18.47 | 21.30 | 23.57 | 14.02 | 29.12 | 1.26 |
| xyz | Overlap 1 | 3/798 | 2 | 3 | 14.75 | 18.26 | 24.03 | 15.06 | 11.39 | 28.77 | 1.26 |
| xyz | Overlap 2 | 4/798 | 3 | 4 | 14.76 | 17.86 | 23.86 | 14.26 | 13.17 | 28.33 | 1.32 |
| desk | Overlap 1 | 1/613 | 1 | 2 | 15.16 | 18.94 | 22.36 | 36.48 | 16.43 | 29.55 | 1.24 |
| desk | Overlap 2 | 1/613 | 1 | 1 | 15.07 | 18.63 | 23.93 | 30.34 | 14.67 | 29.07 | 1.26 |

- `reports/l4-dual1`, commit `5e4cbff`. Rust uses the existing native-flow-rust preset. Adaptive and Fixed use resident mapping. Incremental uses adaptive keys and a moving graph suffix. The order was Rust, Adaptive twice, Rust, Fixed, Incremental on xyz, then Adaptive and Rust on desk.
- `reports/l4-dual2`, commit `2f30996`. Isolated uses bootstrap and separate CPU placement. Graphs additionally captures the hot frontend TensorRT blocks. The order was Graphs, Isolated, Graphs, Isolated on xyz, then Graphs and Isolated on desk. For the first xyz graph trial model load was 4.03 s, TensorRT setup 4.45 s, warm-up 0.59 s, capture and verification 0.25 s. The 12 blocks replayed 1,140 times in total, excluding probes.
- `reports/l4-dual3`, commit `c0bce46`. Overlap is Isolated with deferred depth consumption. Order was xyz, desk, desk, xyz. Across these four trials, publication missed 9 of 2,822 deadlines and receipt missed 10. xyz run 1 averaged 264% CPU across the process tree, sampled peak RSS 3.47 GiB, GPU utilization 5.95% and peak GPU memory 2,466 MiB. The sampling interval was 200 ms and may miss spikes.

All three roots contain raw evidence under `bundle/artifacts`, offline W&B, local MLflow and per-run Plotly. Matched comparisons are under `reports/deadline-comparison-3/{xyz,desk}` on the Mac. Do not commit local orchestration files, engines, inputs or model weights.

**Interpretation.** The process architecture reduced observed deadline misses on both routes. Four misses near initialization appeared in each initial adaptive xyz replay. Neither CUDA graph capture nor deferred first flow produced a consistent additional advantage. Isolating cores and changing warm-up together confounds their individual effects. Desk online accuracy varies substantially and can regress while final corrected accuracy improves. No variant demonstrated a sustained hard 30 Hz guarantee. The old and new paths also differ in how many keyframes they request and what corrections an online consumer sees. These runs do not isolate a language effect.

### Separate Mac controls

- Two registered RGB-D trials per route using the native lane with a fixed three-frame interval, measured sensor calibration and no learned mapper. xyz produced 798 poses each, zero fixed misses both times and SE(3) ATE 7.55 cm. Desk started after 18 RGB frames without past depth, produced 595 poses each, had zero then two misses and SE(3) ATE 9.39 and 9.37 cm. All eligible poses were retained. See `reports/rgbd-local`.
- Bounded delayed-position fusion passed in-order equivalence tests at and between IMU samples. Three six-second simulated intervals per rate with stationary inputs, a 10 Hz position update delayed 40 ms, and no pacing gave 200 Hz predict p99 of 0.136–0.166 ms and correction p99 of 1.28–3.91 ms. At 1 kHz these were 0.147–0.157 ms and 5.85–6.00 ms. These are synthetic service times only. See `reports/development-v2/lag-timing.json`. A live VIO backend still needs calibrated inputs, ordered updates and independent scheduling.

### Continuation

The target-specific engine PR #74 passed parity on the RTX 3090 Ti and merged. The on-device engine uses commit `3a47715`. Compare the default build, tuned build, graph replay and PyTorch using recorded hardware and inputs. Keep the two architectures selectable. Prioritize reducing desk online drift, full visual loss recovery, recording consumer actuation time, stress testing concurrent perception, and testing with calibrated visual-inertial data. Full-network acceleration, other sensors, hardware-in-the-loop trials and independent reproduction remain open. Do not use a smoothed pose or an uncalibrated monocular position as a live metric fix.


## RTX 3090 Ti validation

A separate Ubuntu host ran the same two TUM routes on an RTX 3090 Ti with 24,564 MiB, driver 580.196.07, CUDA 13.0, PyTorch 2.14.0+cu130, TensorRT 10.16.1.11 and OpenCV 4.10. CPU 0 served local tracking and the mapper used CPUs 1–3 and 5–7. CPU 4 is the sibling of CPU 0. The locked source at `c0bce46` supplied the first default and PyTorch runs. The engine worktree at `3a47715` used the same uv lock, compiled lane, scheduler, GPU, checkpoint, resolution, seed, bootstrap and two-thread limits. Local package extraction supplied OpenCV without global installation.

The level-5 build targeted 436 rows. It passed numerical checks on all 24 blocks with maximum relative L2 of 0.000503. Building and verifying took 8.55 s. Loading and rechecking this engine took 0.18–0.22 s. Saving the engine does not embed DA3 weights. These commands accelerate only the DINO MLPs. One first-block diagnostic used 4 × 109 × 384 synthetic inputs and real weights, with 12 alternating rounds of 250 calls. Median synchronized wall time per call was 126.7 µs for the separately built level-2 engine, 152.6 µs for level 5 and 68.5 µs for level 5 with graph replay. Exclude this diagnostic and three short smoke checks from route scores.

The table uses the L4 definitions. Misses agreed at publication and subscriber arrival. The initial default level-2 engine was ephemeral. Cached L2 and L2 graphs used a separate saved level-2 build. Tuned and Graphs used the same saved level-5 engine without and with graph replay respectively. Trial order was Default, PyTorch 1, Tuned 1, Graphs 1, PyTorch 2, Graphs 2, Tuned 2, both desk trials, L2 graphs 1, Cached L2 and L2 graphs 2.

| Route | Configuration | Misses | Next | p50 | p95 | p99 | Online | Corrected | FPS | J/frame |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| xyz | Cached L2 | 4/798 | 2 | 9.18 | 15.71 | 20.63 | 12.94 | 13.40 | 29.56 | 3.49 |
| xyz | L2 graphs 1 | 2/798 | 2 | 9.24 | 16.03 | 18.58 | 9.33 | 12.82 | 29.32 | 3.49 |
| xyz | L2 graphs 2 | 4/798 | 2 | 9.13 | 15.57 | 22.63 | 13.60 | 12.77 | 29.12 | 3.56 |
| xyz | PyTorch 1 | 6/798 | 5 | 9.17 | 17.23 | 23.84 | 11.60 | 13.06 | 29.06 | 3.41 |
| xyz | PyTorch 2 | 2/798 | 3 | 9.11 | 16.12 | 22.15 | 13.67 | 13.80 | 29.17 | 3.52 |
| xyz | Default TRT | 4/798 | 4 | 9.14 | 16.25 | 19.80 | 10.97 | 13.37 | 28.95 | 3.43 |
| xyz | Tuned 1 | 5/798 | 3 | 9.11 | 16.54 | 22.08 | 12.54 | 12.99 | 29.63 | 3.43 |
| xyz | Tuned 2 | 4/798 | 4 | 9.19 | 16.43 | 21.54 | 12.78 | 13.89 | 29.28 | 3.51 |
| xyz | Graphs 1 | 7/798 | 7 | 9.26 | 15.88 | 26.45 | 11.22 | 14.29 | 29.54 | 3.47 |
| xyz | Graphs 2 | 2/798 | 3 | 9.09 | 15.93 | 19.78 | 11.71 | 14.89 | 29.22 | 3.54 |
| desk | Tuned | 2/613 | 1 | 9.39 | 15.36 | 22.13 | 34.77 | 16.26 | 29.48 | 3.48 |
| desk | Graphs | 3/613 | 3 | 9.32 | 15.88 | 23.14 | 30.48 | 16.96 | 29.43 | 3.49 |

**Finding.** All 9,206 input frames produced poses. Forty-five missed the fixed deadline. The late group had median decode time 22.93 ms versus 4.68 ms for on-time frames, with wake-up delay 0.146 versus 0.091 ms. The remaining decode-to-publication work also increased from 4.40 to 11.98 ms. All late frames already used the smaller feature budget. This association does not identify the source of the slowdown. Profile preemption, CPU frequency, PNG decode and cache effects before further GPU tuning. Peak sampled whole-device memory was about 8,275–8,288 MiB with graphs and 2,999–3,037 MiB for TensorRT without graphs. Preserve the default build as an option. No configuration consistently met every 30 Hz deadline.

Mac evidence is under `reports/rtx3090ti-dual`. Use `verified/{xyz,desk}/comparison.html` and `scores.json` for the complete comparison, `bundle/artifacts` for per-trial traces and `bundle/engines` for private target binaries. The two engines were hashed on the bench and verified again on the Mac. The wrapper was smoke tested offline. The recorded trials are same-team engineering measurements. No independent reproduction or onboard sensor-to-actuator guarantee.
