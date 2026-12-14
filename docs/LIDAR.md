# Spinning LiDAR with IMU

## 2Fast-2Lamaa scan odometry

Build the MIT-licensed [upstream odometry core](https://github.com/clegenti/2fast2lamaa/tree/fbeb70b3d658e955400f36272253ac403cf50652) from a clean checkout using g++, pkg-config, Eigen3, Ceres 2.2, glog and gflags development files. No ROS nodes, GP map, pose graph, loop correction or localization step are run. The executable links the upstream State and LidarOdometry implementation.

~~~bash
bash cpp/2fast/build.sh /path/to/2fast2lamaa build-lamaa
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LAMAA_CHECKOUT=/path/to/2fast2lamaa LAMAA_BINARY=$PWD/build-lamaa/odometry
uv run --no-sync pytest -q tests/test_fast_lamaa.py
for n in 1 2; do
  uv run --no-sync python scripts/benchmark_lamaa.py --checkout "$LAMAA_CHECKOUT" \
    --binary "$LAMAA_BINARY" --output "reports/room/trial-$n"
done
~~~

The fixture uses a stationary six-plane room. The separate benchmark ray-casts a 16-ring spinning sensor in a box, starting at 0.6 m/s along x and accelerating at 0.4 m/s² along y. Twenty scans at 10 Hz contain 720 azimuths each. The simulated 200 Hz IMU and LiDAR are noiseless and aligned. The reference is scored only after the run. Synthetic wall geometry, short duration and fixed orientation make this an integration check. Upstream sampling can vary between repeats.

To use external data, pass FastLamaa to run_sensors with one IMU at the body frame and one LiDAR anchor. Supply nonoverlapping scans in start-time order with points in meters, sorted nanosecond offsets, and one true integer channel per point. The IMU must span the whole sequence and extend past one mean scan period from the final start. Use actual extrinsics. The bridge uses upstream default noise and gravity (9.8 m/s²) and one solver thread. For bounded clips it buffers all observations before solving. It exports the transform callback at each original scan start, converted from body to LiDAR. A skipped terminal scan can leave the solver waiting for data. The parent timeout aborts the trial. Missing estimates fail this adapter's strict complete-scan contract.

## External map results

Use `uv run --locked scripts/import_lidar.py --method voxel-slam --stage final --revision SHA --estimate alidarState.txt --reference body.tum --output NEW_DIR` for the [Voxel-SLAM](https://github.com/hku-mars/Voxel-SLAM/tree/70fc8a28d63823d5989ff184daeea0787b672398) saved session format. For a 2Fast-2Lamaa gp_map CSV select `--method 2fast2lamaa` and the matching stage. Verify timestamps, body frame and stage independently before comparing to a reference. This import records supplied revisions, hashes and SE(3) accuracy only. It does not run ROS, measure runtime, or validate the source of the supplied trajectory.
