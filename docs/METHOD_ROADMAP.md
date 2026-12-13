# SLAM and state-estimation method roadmap

## Validation ledger, 2026-12-13

An implementation is a callable code path. A test can use a fixture. A benchmark requires measured replay with scope, inputs and coverage. Reproduction requires independent agreement with the publication's protocol and results. **No new paper has been reproduced.** Trials below are CPU-only. Read [verification notes](VERIFICATION.md) before comparing any numbers.

| Method | Implemented scope | Tested | Measured scope | Outstanding |
|---|---|---|---|---|
| AMB3R design | Existing RGB frontend, backend, concurrent and sequential routes | TUM regression, synthetic training and export | Historical TUM results kept separate | Published protocol |
| [VGGT-SLAM 2.0](VGGT_REPLAY.md) | Headless CLI and separate CPU path | Pinned pose export, overlap and real BF16 model | Two five-frame TUM smoke trials | CUDA, actual loop retrieval and long routes |
| [OpenVINS](EUROC.md) | Native stereo plus IMU bridge | Compiled upstream and calibrated replay | Two complete EuRoC V1_01_easy runs | More routes, TUM-VI calibration |
| [FoundationVIO](EUROC.md) | RGB plus IMU staging and upstream CLI | Real DA3-Small inference and loader | Short EuRoC windows with and without a prior override | Full sequence, upstream model and loop protocol |
| [MASt3R-Fusion](EUROC.md) | External VI adapter | Fixtures for staging and update traces | None | Upstream permissions, CUDA, checkpoints and live validation |
| [2Fast-2Lamaa](LIDAR.md) | Native IMU scan odometry and saved gp_map CSV | Real C++ optimizer on simulated scans | Two synthetic moving-room trials | Physical sensor trials and GP mapping |
| [Voxel-SLAM](LIDAR.md) | Saved body trajectory import only | Format fixture | None | ROS Noetic, PCL, Livox and matched recording |
| [Native error-state filter](INERTIAL.md) | 15-state EKF, preintegration, asynchronous GNSS | Jacobians, bias, covariance, antenna and gating fixtures | None | Real navigation and consistency trials |
| AERO-VIS | [DAVIS ingestion](EVENTS.md) only | Single event stream plus IMU | Ingestion throughput only | Verify [code release](https://ethz-mrl.github.io/AERO-VIS/) and stereo event calibration |
| Semantic association-free SLAM | [Pair and landmark scoring](APPROACHES.md) only | Synthetic association tests | None | Verify implementation and object-level data |

## Additional research candidates

These are literature leads. No code or licensing assessment is implied.

- [Stereo visual odometry with in-the-loop geometric feed-forward models](https://arxiv.org/abs/2611.25445). Test whether sparse stereo constraints keep dense predictions metric. Compare with a stereo-only baseline using identical image pairs and independent depth references.
- [sqrtVINS-based 360 visual-inertial systems](https://arxiv.org/abs/2611.20568). Add an explicit dual-fisheye projection model and validate pixel-to-ray round trips before attempting Hilti-Trimble replay. The current pinhole/radtan calibration is insufficient.
- [LIN-SLAM](https://arxiv.org/abs/2610.21199). Use matched LiDAR and IMU inputs to isolate neural mapping cost and compare geometry with a held-out reference surface independently of trajectory accuracy.

## Original priorities, 2026-12-12

The tables and integration order below preserve the original plan. Use the validation ledger above for current status.

| Priority | Method | Inputs | Integration plan | Source |
|---|---|---|---|---|
| P0 | VGGT-SLAM 2.0 (RSS 2026) | RGB | Upstream adapter; validate projective-to-rigid pose export, submap and loop behavior | https://github.com/MIT-SPARK/VGGT-SLAM |
| P0 | FoundationVIO (Oct 2026) | RGB + IMU | Upstream adapter after timestamped sensor contract; compare metric scale and IMU factors | https://arxiv.org/abs/2610.14951 ; https://github.com/ori-drs/FoundationVIO |
| P0 | MASt3R-Fusion (Sep 2026) | RGB + IMU, optional GNSS subject to upstream support | Verify source/license, compare sensor ablations | https://doi.org/10.1016/j.isprsjprs.2026.06.022 |
| P1 | Voxel-SLAM (2026 journal) | LiDAR + IMU | Isolated native process; adaptive voxel map and sliding-window estimation | https://doi.org/10.1002/aisy.202501081 |
| P1 | 2Fast-2Lamaa (Jun 2026) | LiDAR + IMU | Continuous-time scan timestamps, deskewing, distance-field mapping; verify upstream availability | https://doi.org/10.1177/02783649261451003 |
| P2 | AERO-VIS (May 2026) | Stereo events + IMU | Asynchronous event replay; measure latency and throughput | https://arxiv.org/abs/2605.07885 |
| P2 | Semantic semi-incremental data-association-free SLAM (Jul 2026) | Odometry + semantic landmark observations | Separate object-level association benchmark; verify code availability | https://arxiv.org/abs/2607.23384 |

## Baselines to add (not recent research)
- ORB-SLAM3 (sparse geometric SLAM), OpenVINS (filter-based VIO), DROID-SLAM (learned iterative dense BA), FAST-LIO2 (LiDAR-inertial filtering). Verify upstream licenses and dependency versions before distributing adapters.
- A small native Python error-state EKF and IMU preintegration reference with synthetic ground truth, numerical Jacobian tests and covariance consistency checks. Never label these as reproductions of external systems.

## Integration order
1. Add an upstream VGGT-SLAM adapter using the current RGB protocol; support isolated subprocess execution if dependencies conflict, with process-tree resource accounting. Keep existing AmberApproach behavior unchanged.
2. Add typed timestamped sensor packets (camera, IMU, LiDAR, GNSS, events), calibration and extrinsics, explicit clocks and units, deterministic replay, capabilities and unsupported-input rejection. Preserve existing RGB API via a compatibility adapter.
3. Add SE(3) metric-scale and Sim(3) monocular evaluation tracks. Record pre-correction online estimates separately from final trajectories, failures, missing poses and relocalization. No ground truth in method inputs.
4. Integrate FoundationVIO and OpenVINS; evaluate EuRoC and TUM-VI with calibrated sensors. Add MASt3R-Fusion once source/license and setup are verified.
5. Add LiDAR methods on suitable timestamped calibrated datasets (e.g. KITTI or newer multi-sensor datasets after verifying sensor availability). Extend to events on appropriate datasets only.
6. Evaluate semantic association separately, with data association and map quality metrics.

## Acceptance gates
- Pin source revision, checkpoint hashes, dependency lock, hardware, precision and sensor subset; record licensing and attribution separately for code and weights.
- Unit tests for frames/extrinsics, timestamp ordering, sensor dropouts, bias propagation, covariance and pose export; deterministic replay and lifecycle tests.
- Matched dataset inputs, sampling, alignment, coverage, ATE/RPE, scale drift, tracking failures and recovery; report map quality only with compatible reference geometry.
- End-to-end latency p50/p95/p99, throughput, CPU and GPU memory, initialization and final drain separately, repeated fresh-process runs. Do not compare offline corrected trajectories with causal online ones.
- For estimators exposing covariance, measure NEES/NIS and empirical coverage with appropriate observable subspace and ground truth uncertainty.
- Mark each method cataloged, adapter implemented, smoke-tested, benchmarked or reproduced independently. Never infer later status from earlier status.
