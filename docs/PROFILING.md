# Real-data profiling

The profiling work is stacked on the concurrency PR. It adds measurement to the
TUM benchmark runner; normal `slam-lab run` and `SlamSystem` use have no profiler.

```bash
uv sync --project environments/da3 --locked
uv run --project environments/da3 --no-sync src/slam_lab/solvers/da3/run.py scripts/profile_tum_matrix.py --output reports/my_diagnostics
uv run --project environments/da3 --no-sync src/slam_lab/solvers/da3/run.py scripts/report_profile_matrix.py reports/my_diagnostics
```

The matrix runs four fresh processes, one at a time: default sequential, default
concurrent, passive concurrent, passive sequential. It fixes PyTorch/OpenMP/BLAS/
MKL thread limits to two and resets inherited waiting overrides; passive trials
set only `OMP_WAIT_POLICY=PASSIVE`. Each run uses the same pinned DA3-Small
checkpoint, TUM freiburg1_xyz, 80 original RGB frames sampled every tenth frame,
resolution 168, window 12, view-selection stride 3 and two pending windows.
This is one trial per cell: a sensitivity check, not a variance estimate.

## Measurement contract

- Linux current process and all threads; subprocesses excluded.
- Timer starts after checkpoint download/loading and input hashing. RGB decode,
  persistence, tracking, mapping, optimization, backpressure and final drain are
  included. Plotting, metric evaluation and report writes are excluded.
- CPU seconds are user + system time; 100% CPU means one occupied core.
- RSS/USS include both model instances and allocator caches. Peaks are sampled at
  a nominal 200 ms; actual gaps are recorded. They are not allocator high-water
  marks. Concurrent RSS/USS reads are not an atomic memory snapshot.
- Resource metrics include OS threads (including idle pools), storage I/O,
  syscall counts, page faults and voluntary/involuntary context switches.
- Cgroup CPU-stat deltas measure container-wide quota throttling, not all host
  scheduling or CPU-frequency effects.
- Stage spans cover tracking, local mapping, graph integration and optimization.
  Spans overlap; integration contains optimization, so they must not be added
  into an end-to-end runtime. Stage caller-thread CPU excludes native workers.
- Profiling overhead is included in every cell. No GPU/VRAM, power, thermal or
  hardware-performance-counter measurement is claimed.

## Artifacts and checks

Each trial retains `results.json`, input/checkpoint/source hashes, trajectories,
`profile/summary.json`, `profile/samples.csv` and `profile/stages.json`.
The report generator checks identical inputs/settings/source across the matrix,
recomputes metrics and compares online/corrected ATE against independent `evo`.
Large frame/submap caches are not committed; the experiment recreates them.

[Experiment tracking](EXPERIMENTS.md) describes W&B export and external artifact storage.
Generated reports and raw profiles are ignored by Git.

## Complete room routes

For spatial traversal and revisit tests, use:

```bash
uv run --project environments/da3 --no-sync src/slam_lab/solvers/da3/run.py scripts/profile_tum_routes.py --output reports/new_routes
uv run --project environments/da3 --no-sync src/slam_lab/solvers/da3/run.py scripts/report_tum_routes.py reports/new_routes
```

This runs `freiburg3_long_office_household` and `freiburg1_room` sequentially and
concurrently in separate processes, reversing mode order on the second route.
Every tenth original RGB frame is retained across the full recording, without a
frame cap. `--repeats 3` repeats the matched comparisons with reversed order.
`corrections.json` records when each graph update reaches the tracker;
`loop_corrections.json` joins those updates to the loop edges admitted by the
backend. An admitted edge is not independently verified as a true closure.

KITTI 07 and 00 are the next planned scale tests. Official KITTI downloads
require an account login; provide the licensed odometry sequences, calibration,
timestamps and ground-truth poses to run those tests. The current route runner
covers TUM only.

## Offline subprocess mode

The neutral runner enables tree profiling for `execution_mode=offline-subprocess`. Use a fresh Linux parent per trial, no unrelated children, and wait for all descendants before returning. CPU totals use self plus the delta of RUSAGE_CHILDREN (including children shorter than a sampling period). Live CPU curves are approximate around exits. RSS sums can count shared pages more than once. Sampled memory can miss short jobs. Child process creation and loading are timed inside finish for batch adapters. The factory duration is reported separately and excluded from throughput. Per-push percentiles measure spooling, never causal tracking. GPU memory is unavailable. The legacy profiler remains parent-only.

On macOS, psutil lacks process I/O counters and CPU affinity. The profiler omits
those fields when unavailable. Run from a terminal with process inspection access
for USS and thread sampling. Treat Linux and Mac trials as separate environments.
If macOS denies child USS, the tree sample retains accessible RSS, CPU and thread
counts. USS is blank for that sample and its run peak is omitted.

## CUDA replay (experimental)

Install the separate solver with `uv sync --project environments/da3 --locked --extra gpu`. Use
`uv run --project environments/da3 --no-sync src/slam_lab/solvers/da3/run.py scripts/benchmark_tum.py --device cuda --warmup --download --sequences freiburg1_xyz --max-frames 8 --revision e08cab65ca0ec38e7826075418411ab90cab4da3 --output reports/smoke`.
CPU remains the default. This uses the reduced 168-pixel Small/Small baseline.
The cap counts sampled frames. Omit it for the full sampled route. Each process
loads two models, then optionally reconstructs a synthetic shifted image pair
with each. Timings are in environment.json. Inference spans time the adapter
including preprocessing and CPU output conversion. They overlap other stages.

NVML records utilization, used MiB and supported board power on the CUDA device
by UUID. Energy integrates samples using elapsed times between the first and
last process samples, which bracket the replay. It includes idle and unrelated
device work. Avoid shared GPUs. Unsupported power yields no energy estimate.
W&B and Plotly use recorded samples. Sim(3) stays primary. Additional SE(3)
scores expose scale error without fitting it away. Do not pool device types,
warm-up policies, checkpoints or sampling configurations.

## Experimental batched graph

Pass --batched-graph to benchmark_tum.py or set batched_graph in SlamConfig.
The default scalar solver remains available for comparison. Each solve
snapshots graph arrays and evaluates all edge residuals together. The
translation Jacobian acts along the rotation axis and in its normal plane
using the integral of the scaled rotation. Bounds, sparse finite differences,
gauge, baseline whitening, iteration limits, graph schedule and block Huber
loss are unchanged. Roundoff and concurrent scheduling can change results.
Measure accuracy and coverage alongside speed. Use sampled source duration
divided by complete replay time for an offline real-time factor. A factor
above one cannot guarantee individual pose deadlines or safe robot control.

## Online pose deadlines

For capacity, run benchmark_tum.py with --stride 1 on a short clip first.
Stride one takes every source image. Default stride ten samples about 3 Hz
on TUM. Compare sampled_duration_s / replay_elapsed_s (realtime_factor)
only for unpaced trials with matching input. Timing includes final drain.

For a separate latency trial add --paced. After constructing the system,
release the first frame immediately and schedule the rest against that same
monotonic origin using source timestamps. No frames are dropped on backlog.
deadlines.csv includes time from scheduled release through decode and push,
including any existing backlog. An online result must be ready strictly before
the following sampled release. The last frame has no observed next release,
so its slack is NaN and it contributes only to latency percentiles. Negative
slack means late. Delayed graph corrections are separate. Paced replay
includes waiting, so its real-time factor cannot establish spare capacity.
Neither mode measures an actual camera, controller, transport or actuator.

To repeat a native-rate prefix on a fresh L4 from the Mac, use the same
pushed revision for both groups. Each invocation retrieves reports and
stops its VM. Check actual device metadata before comparing sessions.

~~~sh
rev=$(git rev-parse HEAD)
uv run --no-sync python -m slam_lab.remote --adc --commit "$rev" --batched-graph \
  --stride 1 --frames 80 --output reports/native-capacity
uv run --no-sync python -m slam_lab.remote --adc --commit "$rev" --batched-graph \
  --stride 1 --frames 80 --paced --output reports/native-paced
~~~

For the complete sampled routes use --stride 10 --full in place of
--stride 1 --frames 80, select --sequence freiburg1_xyz or freiburg1_desk
and give each group a fresh output directory. Use --repeats for separate
processes within the same VM. Preserve settings on --recover.
