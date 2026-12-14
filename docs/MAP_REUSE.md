# Localization against a changing map

Research plan, 2026-12-13. Boreas overlap and example images checked.
No frozen-map localization method has been scored here.

## First indoor test

Use the [Bonn LILocBench](https://www.ipb.uni-bonn.de/html/projects/localization_benchmark/)
public ground-truth sequences. Build once on `mapping`, record the map hash
and start each query with a fresh estimator. Test `static_0` first, then
`dynamics_0` (people), `lt_changes_0` (furniture and boxes), and
`lt_changes_dynamics_0` (both). The mobile base carries RGB-D and 2D laser
sensors. Poses use a shared frame and refer to base_link. Convert camera
predictions with the calibrated extrinsic. The smaller camera-free bags
support a laser baseline only. Data terms are CC BY-NC-SA.

For head motion, [LaMAR](https://lamar.ethz.ch/) includes head-mounted AR
captures registered to laser scans. [RIO10](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123520460.pdf)
tests indoor RGB-D camera relocalization across scene changes. These are
proxies for perception. For real biped motion, [KILVO](https://github.com/JixinGao/KILVO)
has 15 Unitree G1 sequences with cameras, LiDAR, IMU and derived foot
kinematics. Its [endpoint labels](https://github.com/JixinGao/KILVO/blob/main/dataset_info.md)
support absolute error in start-to-end distance. This scalar misses
direction and intermediate drift. Do not compute trajectory ATE from it.
Confirm separate data terms before acquiring these sets.

## Driving pilot

Use [Boreas](https://registry.opendata.aws/boreas/) (UTIAS ASRL, CC BY 4.0),
[localization split](https://github.com/utiasASRL/pyboreas/blob/master/pyboreas/data/splits.py)
and [ENU conventions](https://github.com/utiasASRL/pyboreas/blob/master/DATA_REFERENCE.md).
Reference is boreas-2020-11-26-13-58. Both queries are development drives.
Use inclusive camera UTC microseconds from applanix/camera_poses.csv.

| Query | Reference range | Query range | Query frames | Path m | Median separation m |
|---|---|---|---:|---:|---:|
| boreas-2020-12-18-13-44 | 1606417367048872–1606417425449199 | 1608317326960523–1608317385760782 | 589 | 622.6 | 0.324 |
| boreas-2020-12-01-13-26 | 1606417824951381–1606417885501710 | 1606847871997898–1606847934248136 | 1239 | 639.9 | 0.259 |

For each query camera center, find the closest reference in 3D. Require
separation at most 2 m, both horizontal speeds above 2 m/s and velocity
directions within 10 degrees. Select the longest consecutive passing run
by frame count. Sum the 3D query increments for distance. These are
deliberately favorable route matches. Never expose nearest neighbors or
query poses to the estimator. The segments cover different parts of the route.

The first [reference](https://boreas.s3.us-west-2.amazonaws.com/boreas-2020-11-26-13-58/camera/1606417399699056.png)
and [revisit](https://boreas.s3.us-west-2.amazonaws.com/boreas-2020-12-18-13-44/camera/1608317356360653.png)
show changed sunlight and a vehicle. The second [reference](https://boreas.s3.us-west-2.amazonaws.com/boreas-2020-11-26-13-58/camera/1606417855651548.png)
and [revisit](https://boreas.s3.us-west-2.amazonaws.com/boreas-2020-12-01-13-26/camera/1606847903148018.png)
show snow and partial obscuration. These observations apply to the sampled frames.

## Evaluation and integration

- Establish the map-to-world transform using reference data alone. Keep
  ground truth in the evaluator. Score absolute translation and rotation
  directly in that frame. Fitting SE(3) or Sim(3) on queries hides false fixes.
- Separate cold starts, prior-assisted starts and recovery after dropout.
  Report time to first sustained fix, recall over all input timestamps,
  confident false fixes, longest outage, coverage and p95 pose age.
  Predeclare position and angular thresholds for each application.
- Keep live obstacles in a temporary layer. Test persistent map updates in
  a separate experiment with held-out revisits to detect map corruption.

## Score saved query poses

Use `slam_lab.map_reuse.score_query` after replay. The reference trajectory
must contain one evaluation pose per query input at that exact timestamp.
Convert both tracks to the same sensor and frozen world frame upstream using
reference-session calibration. Never fit a transform to the query. This
evaluator performs no interpolation, alignment or scale correction.

Run the [query scorer](../scripts/examples/score_query.py) from the repository
root with your two saved TUM-format pose files.

```sh
uv run --locked python scripts/examples/score_query.py query_reference.tum \
  --estimates query_estimates.tum --translation-m 0.1 --rotation-deg 5 --consecutive 3
```

If tracking never returned an estimate, replace `--estimates query_estimates.tum`
with `--complete-loss`. The JSON output uses `null` for undefined errors.

The thresholds above are examples. Both gates are inclusive. Coverage counts
all returned poses. Recall counts correct poses over **all** inputs. RMSE uses
returned poses only. Represent complete loss with a Trajectory containing
arrays of shapes (0,) and (0, 4, 4). Missing estimates and failed gates break
a streak. The sustained-fix time is elapsed acquisition time at confirmation
of the first qualifying streak. Outages start on the first failed input and
end at the next success or last input, whichever comes first. A single missed
final sample therefore adds zero elapsed seconds. The maximum failed sample
count is reported separately.

Optional `confident` boolean flags and `available_s` timestamps have one entry
per returned estimate. Use the acquisition clock for availability. Confidence
flags count false fixes and do not change recall. Unavailable metrics return
`None`. Score each map revision, change condition, start type and online or
corrected stream separately.

## Proposed robotics stack

These repository names describe boundaries for future work. Only slam-lab
is implemented here. Each component should run from a recorded input and
a pinned configuration without starting the others.

| Repository | Responsibility | Output |
|---|---|---|
| slam-lab | Sensor calibration, ego motion, mapping, relocalization | Pose, covariance, frame transform, map revision and tracking state |
| perception-lab | Synchronize sensors, estimate depth, segment and detect in 3D, fuse tracks, separate persistent structure from obstacles | Object IDs, geometry, velocity, class, uncertainty, visibility and free, occupied or unknown space |
| prediction-lab | Forecast interacting agents, occlusions and future occupancy, optionally conditioned on a candidate robot action | Weighted joint trajectories, occupancy probabilities, forecast horizon and validity |
| reasoning-lab | Maintain task state, interpret instructions, choose goals and recovery actions | Goal, constraints, success criteria and fallback |
| motion-planning-lab | Search routes and trajectories, check dynamics, clearance and contacts, replan on scene changes | Time-indexed motion or explicit infeasibility |
| robotics-lab | Pin component versions, define schemas, run simulation, controllers, independent safety checks, replay and end-to-end evaluation | Commands, execution feedback, traces and scenario scores |

### How SLAM feeds perception

Sensors feed both SLAM and perception. Perception uses the time-matched
SLAM pose to compensate for ego motion, fuse observations in the map
frame and distinguish a moving person from a turning camera. Maintain
a continuous local odometry frame for nearby obstacles. Apply global
corrections through the map-to-odometry transform. When localization
degrades, keep local detections, mark global positions uncertain and
suspend persistent map writes. Prediction consumes the resulting tracks
and scene together with ego state. Planning needs both present occupancy
and forecasts. A later perception update can flag moving objects for
subsequent SLAM updates without creating a same-frame dependency cycle.

Use one shared schema version per integration release. Every message carries
acquisition and availability time, clock, frame, units, source and validity.
Preserve sensor time through graph corrections. Tie tracks and forecasts to
the pose and map revision used. Reproject or invalidate them after a frame
jump. A missing observation is unknown space. Keep task-level reasoning
off the control path. An expired plan triggers the platform's validated
fallback, which must account for balance on a biped.

### First integration tests

1. **Perception to prediction.** Use [JRDB](https://jrdb.erc.monash.edu/)
   for pedestrians from a mobile robot and the [nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit)
   for driving. Verify split and annotation compatibility before joining
   tasks. Compare a constant-velocity baseline with a multimodal model.
   Run once on labeled histories, then on causal detector and tracker
   output. Never use future-smoothed tracks. Report dropped actors and
   ID switches alongside detection AP, tracking HOTA and occupancy IoU.
2. **Forecast quality.** Record minADE, minFDE, miss rate at fixed K,
   probability calibration and occupancy Brier score by horizon. Keep
   unmatched actors in the coverage denominator. Use the official
   [nuScenes protocol](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/prediction/README.md)
   for leaderboard comparisons. Report planner-conditioned experiments
   separately. A small best-of-K error can hide bad probability estimates.
3. **Closed loop.** In simulation, move a chair into a mapped corridor
   and have a person step out from behind it. Test each change alone and
   together. Can the robot stay localized, yield, reroute and finish?
   Measure collisions, clearance, task completion, replanning time and
   sensor-to-command latency. Replay alone cannot test alternative actions.
   [Habitat 3.0](https://aihabitat.org/habitat3/) supports social interaction.
   Validate balance, contacts and actuator limits separately in a physical
   robot model before considering humanoid deployment.
