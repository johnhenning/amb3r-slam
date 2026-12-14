# EuRoC stereo visual-inertial replay

Use Python 3.14 with the locked benchmark extra. Separately clone [OpenVINS](https://github.com/rpng/open_vins/tree/69488123ed9362dd44b6f28e7f4680abbff1442b) and check out that revision. Upstream is GPLv3. The optional standalone executable links OpenVINS and is built locally. No third-party source or binary is bundled. Use a clean checkout and a new build directory.

On Linux install g++, pkg-config, Eigen3, OpenCV 4 development libraries, Ceres, glog, gflags and Boost system, filesystem, thread and date-time development packages. The bridge uses C++17, single-threaded OpenCV and synchronous initialization, without ROS, simulation, ground-truth initialization or ArUco. It uses the upstream euroc_mav configuration including online calibration. The adapter evaluates body estimates transformed with the fixed dataset camera extrinsics. It consumes an IMU endpoint past the corrected camera time when available. Its output is a sampled filter trajectory, without offline smoothing.

~~~bash
bash cpp/openvins/build.sh /path/to/open_vins build-openvins
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in 1 2; do
  uv run --no-sync python scripts/benchmark_euroc.py --data data/V1_01_easy \
    --checkout /path/to/open_vins --binary build-openvins/openvins \
    --output reports/ov-full/trial-$n
done
~~~

Supply an extracted [V1_01_easy archive](https://huggingface.co/datasets/pepijn223/euroc-mirror/tree/d05bd6a92a5f456562153f83d65805fea27cb57d) containing mav0. SHA-256 of the tested archive is `a920fe5b5e69a6ad19b32f1cfaf90ac2f59d45dfd1ca18cc9722e07684ba45fa`. Respect original EuRoC dataset terms. Set EUROC_V1_01, OPENVINS_CHECKOUT and OPENVINS_BINARY to opt into the 320-frame integration test.

Use the same binary, calibration, input digest, host and source files across repeats. Evaluation uses state_groundtruth_estimate0, body-to-left-camera conversion, one-to-one matches within 20 ms and SE(3) without scale fitting. Inspect coverage and errors together. Offline wall time includes decoding, hashing, staging, startup and drain. Do not equate it with native filter speed.

## FoundationVIO

Use the [pinned upstream checkout](https://github.com/ori-drs/FoundationVIO/tree/a4148a6c6769a4cd16be3ab8908cf34939ec1f89) with its submodules and separately installed environment. The code is GPL-3.0-only. Weights have separate terms. Point the adapter at a local DA3 directory containing config.json and model.safetensors. The reduced CPU experiment uses [DA3-Small](https://huggingface.co/depth-anything/DA3-SMALL/tree/e08cab65ca0ec38e7826075418411ab90cab4da3), model SHA-256 `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf`, with upstream DA3 revision 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4. The upstream default is a different model.

~~~bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
uv run --no-sync python scripts/benchmark_foundation.py --data data/V1_01_easy \
  --checkout /path/to/FoundationVIO --python /path/to/foundation-env/bin/python \
  --checkpoint /path/to/DA3-SMALL --stride 4 --max-frames 292 --output reports/fvio-01
~~~

The runner samples cam0 at 5 Hz and keeps high-rate IMU. It undistorts with the original K, prepares the default loader format, inverts T_body_camera for Kalibr, supplies EuRoC noise and transforms the predicted body trajectory back to camera coordinates. It uses scarf.yaml as a starting point, with image stride one inside the child. Incomplete final batches may leave frames without poses. Loop closure is off unless explicitly enabled with --loops (requires CUDA and additional checkpoints). The CLI hashes the local model files and upstream lock as provenance. Record actual child packages separately when departing from the upstream environment.

These trials have different sensors, sampling and initialization from OpenVINS. They must be reported separately. Evaluate in SE(3) to expose scale failures. A completed CLI run does not establish accuracy.

Use `--start-frame 200 --max-frames 292` with benchmark_foundation.py for a separate initialization diagnostic beginning 10 seconds into the 20 Hz recording. Frame offsets and caps apply before subsampling. Retain one bounding IMU observation on either side when available. This changes both the initialization window and the scored motion. Keep it separate from the original prefix even if it performs better.

For a separate bias sensitivity trial, append `--bias-sigmas 0.5 0.1` and select a fresh output. These are initial standard deviations for the three accelerometer axes (m/s²) and then the three gyro axes (rad/s). The inherited ScaRF values are 0.01 and 0.000001 respectively. Both priors change together, so this experiment cannot isolate one sensor. The defaults and measured IMU noise stay unchanged. This diagnostic was chosen after inspecting drift on this sequence. It is unsuitable for reporting held-out performance.

## MASt3R-Fusion VI (experimental)

The optional external adapter targets [GREAT-WHU/MASt3R-Fusion](https://github.com/GREAT-WHU/MASt3R-Fusion/tree/f4469ea8e05a9b556611033871b94c3da3cb5164). No top-level code license was evident at this revision. Confirm your permission to run the upstream software and [checkpoint conditions](https://github.com/naver/mast3r/blob/mast3r_sfm/CHECKPOINTS_NOTICE) independently. No upstream distribution, model acquisition or license clearance is included here.

Given a separately provisioned CUDA installation, run `uv run --locked scripts/benchmark_mast3r.py --checkout PATH --python ENV/bin/python --data data/V1_01_easy --output reports/mast3r-01`. The parent takes every second image. The child reads the staged grayscale-compatible RGB and IMU using its EuRoC loader, with internal subsampling set to one and explicit exclusive end index. The working directory is isolated because upstream writes logs, a graph and optional caches. Only the numeric update trace is read. Last estimate per frame wins, including keyframe revisions. The Sim(3) scale field is validated and translation retained per upstream as_SE3. This does not implement global loop optimization or GNSS. Actual CUDA inference is outstanding.
