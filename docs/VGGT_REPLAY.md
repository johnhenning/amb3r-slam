# Experimental VGGT-SLAM 2.0 replay

Install upstream separately following https://github.com/MIT-SPARK/VGGT-SLAM/tree/35327ac28b7d193df9ccc39ba6346052bb6f1207 (Python 3.11 environment). Check out that exact revision before installation; review third-party licenses and pin dependencies/checkpoint hashes. No upstream code or weights are redistributed.

Create method.json with absolute paths:

```json
{"checkout": "/path/to/VGGT-SLAM", "python": "/path/to/env/bin/python", "submap_size": 16, "max_loops": 1, "min_disparity": 50, "execution_mode": "offline-subprocess"}
```

```sh
uv run --no-sync python -m amber_slam.experiment_cli \
  --factory amber_slam.vggt_approach:create --approach vggt-slam-2 \
  --revision 35327ac28b7d193df9ccc39ba6346052bb6f1207 \
  --config method.json --data data/tum/rgbd_dataset_freiburg1_room \
  --output reports/vggt-trial-001
```

The adapter spools RGB PNG files with integer IDs and restores exact original timestamps from the final upstream TUM export. Missing keyframes remain missing; repeated overlap IDs keep the last export. No ground truth is passed to upstream. Upstream stdout/stderr is preserved in runtime/upstream.log.

**Accuracy-only comparison initially.** The current runner's measurement label and process profiling are designed for in-process methods; this adapter includes PNG writes, child startup, model initialization and final processing in elapsed time, excludes child resource use, and push latency measures spooling rather than tracking. Do not compare these performance fields to AMB3R-SLAM. A separate subprocess-aware measurement protocol is required before performance comparisons. No causal online poses are emitted. Upstream viewer startup, dependency installation, pose convention and real GPU execution still require smoke validation. Do not treat the parser unit tests as end-to-end verification.

Paper: https://arxiv.org/abs/2601.19887 (Maggio and Carlone, RSS 2026).

The headless launcher disables viewer construction and the final visualization call in the child. It uses Python 3.11+ safe-path mode and leaves upstream model, flow, submap, loop and TUM export code intact. Pre-stage the upstream weights before timing. With the benchmark and train extras installed, run
`VGGT_CHECKOUT=/path/to/VGGT-SLAM uv run --no-sync pytest -q tests/test_vggt_approach.py`.
This runs the pinned projection and TUM exporter on known transforms with unused visualization imports stubbed. It checks overlap, loop-only submap exclusion and pose direction. A separate CLI fixture exercises child invocation. Neither runs inference.
