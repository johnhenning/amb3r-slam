# Experiment tracking

Use W&B as the experiment dashboard. Git contains measurement code, configuration,
and tests; generated reports, raw profiles and SDK output are ignored. Existing
benchmark measurements can be imported without rerunning model inference.

## What each run contains

One completed replay maps to one W&B run, grouped by experiment cohort. Filter by
dataset, execution mode, waiting policy, resolution, checkpoint and thread count.
Compare replay time, process CPU seconds, mean CPU utilization, sampled RSS/USS,
online/corrected ATE and RPE, stage costs, faults, I/O and context switches.

Resource charts use the captured replay timeline, not the uploader's CPU/memory.
Tracking latency has its own frame axis. Stage wall sums overlap and are not an
additive runtime breakdown. The trajectory diagnostic image and a versioned
`slam-benchmark` artifact retain the full results, input/source/checkpoint hashes,
trajectories, stage spans, correction timeline when present, and environment.
Model weights, original RGB images and large reconstruction caches are excluded.

## Local use

```bash
uv sync --locked --extra benchmark --extra tracking
uv run --no-sync python scripts/export_wandb.py reports/my_experiment --mode offline
```

Offline is the default: this creates local W&B records without authentication or
network upload. To publish, authenticate through `wandb login` or an environment
variable and give the intended destination:

```bash
uv run --no-sync wandb login
uv run --no-sync python scripts/export_wandb.py reports/my_experiment \
  --entity jlh15 --project slam --mode online
```

Keep API keys out of source and command-line arguments. `WANDB_ENTITY` and
`WANDB_PROJECT` can supply defaults. Use `--group` to name a comparison cohort;
keep different machines or protocols in different groups. Source measurements
are never rewritten. Stable run IDs derive from result/profile/environment
content. A local receipt skips repeated completed exports to the same destination;
W&B rejects an existing online run ID rather than silently duplicating its data.

Logging runs after measured replay, so upload time and SDK processes do not
pollute benchmark timings. Retain the original report directories as the portable
source of truth: after moving a report archive to another machine, re-run the
exporter on the extracted reports rather than relying on relocated SDK caches.
Historical aggregate-only summaries are not synthesized into fake individual runs.

## GitHub Actions

The full-route workflow retains reports as a GitHub Actions artifact for 90 days.
It also exports each completed run to W&B when these repository settings exist:

- Secret: `WANDB_API_KEY`
- Optional variable: `WANDB_ENTITY` (default `jlh15`)
- Optional variable: `WANDB_PROJECT` (default `slam`)

Without the API-key secret, it creates offline W&B records and preserves the original
reports for later import. The workflow is manually triggered to avoid rerunning
expensive experiments on every code change. It never commits result files.
Configure the project visibility/access policy in W&B before publishing.

An already-running workflow uses its original checkout; its artifact can be
imported with the same exporter after completion.

## Interactive Plotly report

```bash
uv sync --locked --extra benchmark --extra tracking
uv run --no-sync python scripts/report_interactive.py reports/my_experiment comparison.html
```

The self-contained HTML includes rotatable 3D trajectories, hoverable error and
resource curves, tracking latency and comparison bars. It works without a CDN.
It validates saved ATE against raw trajectories and rejects comparisons with
different input/ground-truth hashes, SLAM configurations, source hashes,
checkpoints, resolutions or thread counts. Hardware and trial order still need
to be matched by the experiment protocol. Keep HTML results outside Git.

## Calibrated reports

The dashboard accepts both legacy corrected results and neutral final trajectories. It recomputes ATE with the stored alignment and timestamp tolerance. Use a separate report root per matched cohort. Reports reject mixed protocols, sensor sets, revisions and measurement scopes. Each row includes estimated and matched counts. Online poses are plotted only when separately emitted. A spooling chart records input preparation, not tracker latency.

Offline W&B export records modality counts, estimate coverage, waited child CPU, sampled descendants and latency kind. External runtime data, raw sensor files, logs and model caches are excluded. Keep raw traces and results beside the generated HTML for audit.

## Optional local MLflow import

Install the benchmark and mlflow extras. Point the importer at one sequence
directory containing results.json, profile and trajectories. For example,

~~~sh
uv sync --locked --extra benchmark --extra mlflow
uv run --no-sync python -m slam_lab.local_tracking reports/l4-xyz-8/trial-001/artifacts/replay/rgbd_dataset_freiburg1_xyz
~~~

The importer writes a local SQLite database and artifacts beneath reports/mlflow.
Use --store to select a separate location outside the replay tree. Keep this
location outside the Plotly comparison input. No server or hosted tracker is
required. Import after replay. A matching finished run is reused based on the
SHA-256 digest of results, profile summary and environment. Resource history
uses sample index as step and records elapsed time. Board telemetry describes
the entire device. Retain the original reports as the primary record.

## Private benchmark explorer snapshot

The private Sites viewer reads a static data.js generated from trusted TUM
reports. To refresh its data, run
`uv run --no-sync python scripts/export_explorer.py reports/data.js`
with a fresh destination, then copy that file to the private Site's dist
directory and deploy the revision. Keep generated data outside Git.
The script reads completed trial folders under reports/l4-xyz-full,
l4-desk-full, l4-xyz-8 and l4-xyz-24, plus local CPU results in
`reports/tum_cpu`. Both exporters accept `--root` for the reports directory
and `--cpu-report PATH` to select a different [CPU run](BENCHMARKS.md). The viewer expects
the L4 Small/Small protocol at stride ten and resolution 168. The exporter
recomputes both alignments, checks stored ATE and associates each error
with the sampled frame. No credentials, model files, images or raw command
lines are needed. Review source reports before publishing any new snapshot.

For the Robotics tab use
`uv run --no-sync python scripts/export_robotics.py reports/robot.js`
and replace dist/robot.js in the same private Site. It expects completed
reports/l4-batch/bundle and reports/l4-paced/bundle archives with per-trial
directories under artifacts, original metrics, environment and deadline
traces. It verifies ground truth, model, sampling, pose error and deadline
counts. Keep the two capacity trials on consecutive images and sampled
routes separate. The published viewer is a snapshot.
