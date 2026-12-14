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

Use Python 3.12 and uv. Run from the checked-out controller branch. Only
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
git, tar, nvidia-smi and python3 with pip. The runner installs uv 0.12.17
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
TUM_DATA_ROOT=$PWD/data/tum AMBER_BENCHMARK_REPORT=$PWD/reports/tum_cpu_2026-09-25 \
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
