# Hybrid monocular tracking on a CUDA host

Experimental. The default benchmark remains dense DA3. This separate method
changes frame persistence, model frequency, numerical precision and the
mapping time span. Accuracy and timing need joint evaluation.

## Run

From the controller, point at an immutable commit containing the tracker.
Each invocation owns a fresh output path. For Colab the hybrid option installs
Debian OpenCV development packages in the disposable VM. On an existing Linux
host specify `--host name` and provision a C++17 compiler, OpenCV 4 video and
calib3d headers and libraries first. The controller never runs apt on that host.

~~~sh
commit=$(git rev-parse HEAD)
uv run --no-sync python -m slam_lab.remote --adc --commit "$commit" \
  --stride 1 --batched-graph --full --output reports/dense-capacity
uv run --no-sync python -m slam_lab.remote --adc --commit "$commit" \
  --stride 1 --batched-graph --full --hybrid-interval 16 --overlap-keys \
  --trt-mlp --output reports/hybrid-capacity
~~~

Repeat with `--paced` in new directories for online deadlines. Omit
`--trt-mlp` to measure the PyTorch hybrid and omit `--overlap-keys` for
synchronous learned updates. Use a single reserved host to alternate methods
on the same VM. Pin input, model and driver versions. Run the shorter
`--frames 80` protocol before full sequences. An existing plan can be
resumed using the same arguments and `--recover` after the remote task ends.

For local builds use `sh native/build.sh build/track.so` after creating
`build/`. Run `SLAM_TRACKER=$PWD/build/track.so uv run --no-sync pytest tests/test_hybrid.py`.
Pass only a trusted library path to `scripts/benchmark_tum.py --native-tracker
build/track.so --keyframe-interval 16` with the usual TUM arguments. The
shared library executes in the host process. Use the isolated environment
created by the remote worker for CUDA validation. TensorRT 10.16.1.11
CUDA 13 libraries and bindings are installed explicitly after the locked
uv sync. They are Linux GPU runtime dependencies outside the portable lock.
The controller records the additional package list, engine verification,
tracker digest and invocation. No serialized engine or model is committed.

## Interpretation

- Sparse tracking uses forward and backward Lucas–Kanade flow, learned depth
  and predicted intrinsics, then RANSAC PnP. VGA processing uses half size.
  Recheck the refined pose against the tracked pixels and require at least
  15 consistent points, half the tracks and local motion within half the
  point depth. Lost tracks trigger a fresh learned key. Input is RGB only.
- Only learned keys persist as uncompressed NPZ files. Windows still overlap
  in keyframe coordinates. The actual key indices are in keyframes.json.
  A correction's anchor ID indexes that list. Online outputs preserve the
  original estimates. Corrected sparse poses rigidly follow their original
  key using the estimated local offset. Changes in graph scale within that
  offset are not interpolated. Monocular scale is unobservable.
- Overlap allows one outstanding learned key. A successful PnP estimate
  releases the online pose immediately while DA3 processes that key.
  An unfinished key can block recovery or the next scheduled key.
  The first frame still waits for initialization. Timestamp pacing includes
  image decoding and backlog. The last frame has no next-frame deadline.
- TensorRT replaces the twelve feed-forward layers in each DA3-Small DINO
  encoder. The matrix products use FP16, GELU uses FP32 and attention,
  heads and preprocessing retain their upstream paths. Model loading,
  engine build with per-block probes and warm-up are separate from replay.
  Replay includes graph drain. The two model contexts never share mutable
  execution state. Worker scheduling can change key selection and accuracy.

## Optional C++ release scheduler

The default --paced loop uses Python. An installation of the trusted
robotics_runtime extension with the replay API enables --paced --native-schedule.
This option runs decode and push on the original caller, including late frames.
Keep the same model, input hashes, hardware and graph settings for comparisons.
The extension is supplied separately and is never downloaded by this flag.

For either scheduler, release.csv contains target release, callback entry and
pose availability in seconds from one host epoch. This includes native setup
and GIL reacquisition. deadlines.csv remains the scoring source. Native
dispatch.csv uses a separate steady clock epoch after schedule preparation.
It includes callback bookkeeping and an unbounded last deadline sentinel.
Do not compare raw epochs or count the last frame in deadline scores.

### Asynchronous flow experiment

Add `--async-flow` to a native tracker run with `--overlap-keys` and rebuild
the tracker library. One serial worker owns learned tracking and correction
application. The caller propagates optical flow from the last successful image,
using the original key pixels for depth and PnP. It verifies any new anchor
against the current image before switching. Only one key may be outstanding.
A due refresh can be deferred while tracking still works. A key already sent
to the backend retains its own corrected pose even if its flow is rejected.

Initialization, genuine loss of geometric support and final drain can block.
Inspect `learned_waits.csv`, `keyframes.json`, the fallback count, rejected
anchors and deferred refresh frames alongside both trajectories. Key selection
and correction timing depend on scheduling. This changes the estimator.
Use paced trials for deadlines and score every input, including recovery.

### Pipelined image ingress

With a `robotics_transport` native extension built for the DA3 solver interpreter,
add `--rust-rgb` to a `--paced --native-schedule` run. The C++ scheduler
releases each PNG for decoding on a producer thread. Decoded RGB bytes
pass through an in-process two-slot Rust FIFO with backpressure, one additional
image at most being decoded or waiting for a slot. No expiration or skipping.
The caller consumes images serially. A failed consumer wakes a blocked producer.

`dispatch.csv` now measures the decoder callbacks. `release.csv` records
original release, start of consumption after decode and online pose readiness.
Compare release-to-ready across variants. Service time alone excludes decode
in this mode. `ingress.json` includes accepted and delivered counts, maximum
queue occupancy and full-send retries. This path copies payloads.

### Compose a replay

`scripts/benchmark_tum.py --pipeline NAME` selects a complete replay policy.
The CLI keeps separate parameters for the library path, key interval, model
and graph configuration. Every run records the resolved component names
in `results.json`. Existing flags are accepted through a single compatibility
adapter. Combining legacy mode flags with a preset raises an error.

| Name | Tracking | Release | RGB |
| --- | --- | --- | --- |
| dense | Learned | Immediate | Inline |
| paced | Learned | Python timestamps | Inline |
| sparse | Direct key, serial | Immediate | Inline |
| overlap | Direct key, worker | Immediate | Inline |
| native-overlap | Direct key, worker | C++ timestamps | Inline |
| native-flow | Chained flow, worker | C++ timestamps | Inline |
| native-flow-rust | Chained flow, worker | C++ timestamps | Rust FIFO |

For Python callers, pass a `Pipeline` as the `pipeline=` keyword of
`run_tum_sequence`. For example, isolate release scheduling with two
configurations built from one tracker. Each trial still gets its own
worker, model instances, output directory and timing origin.

The [release example](../scripts/examples/releases.py) prints the two
component sets without starting replay. The default compares immediate
and Python release with the same dense tracker. Add `--tracker ./track.so`
to compare Python and C++ release with one native flow tracker at interval
16. That option needs a trusted compiled tracker and the optional
`robotics_runtime` scheduler installed in the active project environment.

```sh
uv run --locked --extra benchmark python scripts/examples/releases.py
```

To add a component, supply a named factory directly to the constructor.
A `Tracking` factory receives the fresh SLAM core, profiler and cleanup
stack, returning a `Session`. Register cleanup on that stack. Successful
replays drain before cleanup and persist diagnostics after closing the core.
A `Release` binds the monotonic epoch to a dispatcher that calls indices in
order at the requested nanosecond offsets. An `Ingress` invokes that
dispatcher and delivers ordered RGB arrays plus absolute callback start
times from the same clock. It can return channel counters for ingestion
diagnostics. Implementations must join producers on failure. Use unique
component names for experiment tracking. Private native packages are
required only for the providers that use them.

### Repeatable remote comparisons

The Mac orchestrator accepts an optional `remote.Campaign`. A campaign
contains an ordered tuple of `remote.Replay(label, pipeline, frames)`
descriptors. Frame limits are per trial. Include the reserved primary
label `replay` for retrieval. Supply a trusted `provision` callback to
return a shell script that installs optional host dependencies once
before any trial. Use only reviewed setup code with pinned versions and
no embedded credentials. The script hash and ordered trials are part of
the resume manifest. The normal remote CLI remains available unchanged.

Preview the [comparison campaign](../scripts/examples/campaign.py)
locally. It lists a 40-frame smoke trial and two full paced trials. The
preview requires no credentials and allocates no runtime.

```sh
uv run --locked --extra benchmark python scripts/examples/campaign.py
```

To execute the campaign after reviewing the plan and compute costs, add
`--launch --commit SHA --output DIRECTORY` with a trusted, pushed full
commit SHA and a new output directory. This uses the configured Colab CLI
and application default credentials to request an L4. The worker can
download model weights and data. See [remote setup](GPU_PROGRESS.md).
