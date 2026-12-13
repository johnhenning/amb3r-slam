# SLAM and state-estimation method roadmap

Survey date: 2026-12-12. This is a proposed catalog, not a claim of implementation, license clearance, or reproduced results. The current method-neutral runner (see APPROACHES.md) supports only in-process monocular RGB and final TUM trajectories with Sim(3) evaluation.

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

No production adapter, new dependencies, or benchmark results are included in this roadmap.
