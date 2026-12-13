# GPU handoff · 2026-12-13

The Mac mini is the controller. Colab CLI 0.8.0 supports named L4/T4 sessions,
noninteractive SSH commands and named stop. A public Ed25519 key exists.
Google OAuth retrieval failed with Keychain -25308, ADC was absent and the L4
creation attempt aborted before provisioning. No remote hardware, compute-unit
balance, CUDA results or GPU performance numbers have been verified. A T4
request would hit the same sign-in requirement. Never put tokens in reports.

## Ledger

- Merged [#29](https://github.com/johnhenning/slam-lab/pull/29) after Mac tests
  and Linux CI. Five original profiler failures resolved. Mac baseline after
  this fix was 87 passed and 10 external tests skipped.
- Draft [#30](https://github.com/johnhenning/slam-lab/pull/30) adds CUDA DA3
  replay, process-tree sampling, NVML traces, energy, SE(3), p99, W&B and
  Plotly. Linux CI passed. Telemetry fixtures are unit checks.
- The stack/gpu-runner branch adds the controller. Local shell tests cover
  disconnect after launch, failure logs, resume and teardown. Live SSH and
  GPU integration, benchmarking and independent reproduction remain open.
- Fixture gaps include extracted TUM, archived reports, OpenVINS, EuRoC,
  2Fast-2Lamaa, the VGGT exporter and FoundationVIO loader. See
  [verification](VERIFICATION.md) for historical CPU evidence only.

## First live run

From an unlocked Mac terminal check `colab sessions` and `colab usage`.
Use Python 3.12 and uv. Run from the checked-out controller branch. Only
use trusted commits already pushed to GitHub. Remote Git reads public source
without forwarding Mac credentials. Use a new local group for each plan.

~~~sh
uv sync --locked --extra benchmark
rev=$(git rev-parse HEAD)
uv run --no-sync python -m slam_lab.remote --commit "$rev" --output reports/l4-xyz-8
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
is impossible, check `colab sessions` and promptly release the named runtime
with `colab stop -s NAME`. A hard controller crash can also require manual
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
