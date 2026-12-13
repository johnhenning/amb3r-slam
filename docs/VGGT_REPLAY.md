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

The offline protocol includes PNG encoding, child startup, model initialization, processing and export in wall time. Push percentiles measure spooling. Finish includes the entire upstream run. Tree sampling excludes GPU memory. Compare only like scopes. There are no causal online poses or validated GPU results.

Paper: https://arxiv.org/abs/2601.19887 (Maggio and Carlone, RSS 2026).

The headless launcher disables viewer construction and the final visualization call in the child. It uses Python 3.11+ safe-path mode and leaves upstream model, flow, submap, loop and TUM export code intact. Pre-stage the upstream weights before timing. With the benchmark and train extras installed, run
`VGGT_CHECKOUT=/path/to/VGGT-SLAM uv run --no-sync pytest -q tests/test_vggt_approach.py`.
This runs the pinned projection and TUM exporter on known transforms with unused visualization imports stubbed. It checks overlap, loop-only submap exclusion and pose direction. A separate CLI fixture exercises child invocation. Neither runs inference.

## CPU replay without loop closure

For a separate, reduced integration test use [VGGT_SPARK](https://github.com/MIT-SPARK/VGGT_SPARK/tree/13b2c09d36e2d47b7d61f37dd0d61252e6b80aae) and [VGGT-1B](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9) in addition to the same VGGT-SLAM checkout. Supply an environment with CPU PyTorch, torchvision, OpenCV, Open3D, GTSAM with SL4, scipy, matplotlib, termcolor, huggingface_hub and safetensors. Model SHA-256 must be `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`.

~~~json
{"checkout": "/path/to/VGGT-SLAM", "python": "/path/to/env/bin/python", "spark_checkout": "/path/to/VGGT_SPARK", "cpu_checkpoint": "/path/to/model.safetensors", "submap_size": 2, "max_loops": 0, "min_disparity": 0, "execution_mode": "offline-subprocess"}
~~~

Use the CLI above with `--approach vggt-slam-2-cpu-no-loops --data data/tum/rgbd_dataset_freiburg1_xyz --stride 10 --max-frames 5` and a fresh output. Set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=3, MKL_NUM_THREADS=3. Checkpoint hashing is in setup. Loading and BF16 inference are in finish.

The upstream solver constructs a viewer and CUDA retrieval network even with loops disabled. The CPU launcher checks the exact solver file hash before removing those paths and an unused CUDA capability query in memory. It runs the upstream keyframe selector, predictions, scale estimation, SL(4) graph and pose exporter. It retains one shared keyframe and skips an overlap-only tail. It cannot exercise SALAD retrieval or loop verification. Five frames test two overlapping submaps, with too little motion for an accuracy claim.
