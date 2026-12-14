# Experimental VGGT-SLAM 2.0 replay

Install upstream separately following https://github.com/MIT-SPARK/VGGT-SLAM/tree/35327ac28b7d193df9ccc39ba6346052bb6f1207 (Python 3.11 environment). Check out that exact revision before installation; review third-party licenses and pin dependencies/checkpoint hashes. No upstream code or weights are redistributed.

Create method.json with absolute paths:

```json
{"checkout": "/path/to/VGGT-SLAM", "python": "/path/to/env/bin/python", "submap_size": 16, "max_loops": 1, "min_disparity": 50, "execution_mode": "offline-subprocess"}
```

```sh
uv run --no-sync python -m slam_lab.experiment_cli \
  --factory slam_lab.bridges.vggt_approach:create --approach vggt-slam-2 \
  --revision 35327ac28b7d193df9ccc39ba6346052bb6f1207 \
  --config method.json --data data/tum/rgbd_dataset_freiburg1_room \
  --output reports/vggt-trial-001
```

The adapter spools RGB PNG files with integer IDs and restores exact original timestamps from the final upstream TUM export. Missing keyframes remain missing; repeated overlap IDs keep the last export. No ground truth is passed to upstream. Upstream stdout/stderr is preserved in runtime/upstream.log.

The offline protocol includes PNG encoding, child startup, model initialization, processing and export in wall time. Push percentiles measure spooling. Finish includes the entire upstream run. Tree sampling excludes GPU memory. Compare only like scopes. There are no causal online poses. The CUDA protocol below samples device memory separately.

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

## CUDA replay with loop closure

On the Mac controller with Colab ADC and a fresh output path, run

```sh
uv run --no-sync python -m slam_lab.remote --adc --gpu L4 \
  --commit 24776ca2066cd91a9ae134097d5b344cfdca5175 \
  --vggt defaults --sequence freiburg1_xyz --full --stride 1 \
  --output reports/xyz-vggt-new
```

For the five-image integration check replace `--vggt defaults` with
`--vggt smoke` and `--full --stride 1` with `--frames 5 --stride 10`.
Smoke uses submap size 2 and zero disparity threshold. Defaults use 16,
50 and one allowed loop per submap. Both use seed zero, headless upstream
inference, DINOv2 SALAD retrieval and lossless PNG compression level zero.
The remote script requires BF16 support. Use an L4 for this protocol.

See [the runner](../scripts/vggt_cuda.sh) for source pins, weight digests
and the separate Python 3.11 solver environment. The solver uses BSD-2-Clause,
VGGT_SPARK and [VGGT-1B](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9)
use noncommercial terms and the SALAD fork uses GPL-3.0. The
[SALAD release](https://github.com/serizba/salad/releases/tag/v1.0.0)
has no separate weight grant identified here. Restrict this experiment to
research and review upstream terms before reuse.

### Colab L4 measurements, 2026-12-13

The order was xyz, desk, xyz in fresh processes on one VM. Both routes
are TUM freiburg1. PyTorch 2.3.1 used CUDA 12.1. Each replay created
four regular submaps and two loop submaps. Both candidates were accepted
in each run. Device usage sampled every 100 ms peaked at 7350 MiB.

| Route | Poses / inputs | Wall s | Input FPS | Sim(3) ATE m | SE(3) ATE m | Sim(3) RPE m | Rotation RPE ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| xyz 1 | 56 / 798 | 74.08 | 10.77 | 0.01979 | 0.04917 | 0.01455 | 0.619 |
| desk | 54 / 613 | 67.48 | 9.08 | 0.02504 | 0.21049 | 0.02814 | 1.185 |
| xyz 2 | 56 / 798 | 74.42 | 10.72 | 0.01979 | 0.04917 | 0.01455 | 0.619 |

Errors are RMSE over final matched keyframes. RPE uses successive
estimates at variable intervals. The xyz trajectories were byte-identical.
An earlier unseeded xyz run with default PNG encoding also returned the
same trajectory in 175.86 s. Median image staging dropped from 147.4 to
20.5 ms on the first seeded replay. This changes offline staging cost.
It gives no estimate of online pose latency.

Using [compare_keyframes.py](../scripts/compare_keyframes.py) on the 56
common xyz timestamps gave final Sim(3) ATE of 0.15006 m for dense DA3
and 0.13250 / 0.13246 m for hybrid TensorRT. These timestamps were
selected by VGGT. They exclude most of the route and cannot establish
dense tracking accuracy, latency or independent paper reproduction.
