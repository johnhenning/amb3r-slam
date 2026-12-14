# Robotics Lab system design

**Decision record · 2026-12-13** · [Simulation quickstart](SIMULATION.md) · [Map reuse protocol](MAP_REUSE.md) · [Measured GPU results](GPU_PROGRESS.md)

The first integration goal is a robot that returns to a mapped corridor,
recognizes a moved obstacle, yields to a crossing person and resumes its
task. Use the same world model and interfaces in driving and humanoid
experiments. Keep vehicle dynamics, contact models, controllers and
emergency actions specific to each platform.

**Available today** — slam-lab research estimators and offline evaluation,
headless MuJoCo range and humanoid examples, and a Rerun recorder.
**Proposed** — the connected runtime below, shared message schemas,
long-term map service, learned perception and prediction, reasoning,
motion planning, closed-loop control and hardware deployments.
Arrows describe the target interface. They do not imply integration tests.

## 1 · Runtime and feedback

```mermaid
flowchart TB
  S[Robot sensors or simulator] --> T[Time sync and calibration]
  T --> E[SLAM and state estimation]
  T --> P[Perception]
  M[(Versioned map)] --> E
  E -->|Pose and covariance| P
  P -.->|Prior moving object masks| E
  E -->|Local odometry| W[Time-consistent scene]
  P -->|Tracks and occupancy| W
  W --> F[Prediction]
  W --> R[Task reasoning]
  G[User goal] --> R
  R -->|Goal and constraints| L[Motion planning]
  W -->|Current obstacles| L
  F -->|Possible futures| L
  L -->|Trajectory| C[Platform controller]
  E -->|Fast state| C
  C --> V[Independent command checks]
  T -->|Proximity and health| V
  V --> A[Actuators or simulated actions]
  A --> S
```

**Why two paths into perception?** Cameras and range sensors measure the
scene. SLAM estimates how the observer moved. Combining them at acquisition
time lets the tracker distinguish head rotation from pedestrian motion.
Local detections remain useful during global relocalization. Prior dynamic
masks can improve the next estimation update. Never wait on a same-frame
cycle. Reasoning chooses objectives and cannot issue motor commands.

**Execution.** The controller reads a bounded snapshot independently of
model inference. Keep ordered IMU and correction queues with explicit
overflow faults. Coalesce stale image work at the application boundary
only when the estimator supports gaps. Preserve internal SLAM window
overlap and correction ordering. Record queue delay, dropped inputs and
age of the state consumed at each decision. A full queue must never stall
the platform watchdog.

## 2 · Ownership and dependencies

```mermaid
flowchart TB
  I[robotics-lab integration] --> A[Scenario runner and platform adapters]
  A --> S[robotics-sim]
  A --> E[slam-lab]
  A --> P[perception-lab]
  A --> F[prediction-lab]
  A --> R[reasoning-lab]
  A --> L[motion-planning-lab]
  A --> C[Control and safety]
  A --> B[Recorded event stream]
  B --> V[robotics-viz and Rerun]
  B --> Q[Evaluation and experiment tracking]
  A --> D[Versioned robotics interfaces]
```

Arrows here mean uses. The integration repository owns dependency pins,
scenarios, process lifecycle, resource budgets, schema compatibility and
acceptance tests. Domain repositories own algorithms and regression
fixtures. Introduce a small interfaces package first inside robotics-lab.
Keep generated messages independent of Python, C++, ROS and transport.
Offer in-process adapters first, then ROS 2 or an equivalent transport
at process boundaries. Large arrays can use immutable shared-memory
handles with explicit lifetime. Never serialize GPU tensors into logging
on the control thread.

| Unit | Owns | First acceptance test |
|---|---|---|
| slam-lab | Local odometry, global pose, calibration, mapping | Recover on a separate traversal with a frozen reference |
| perception-lab | Depth, segmentation, 3D detections, tracks, free and unknown space | Stationary objects stay stationary as the camera moves |
| prediction-lab | Joint motion hypotheses, uncertainty and future occupancy | Compare tracked and oracle histories against constant velocity |
| reasoning-lab | Task state, goal decomposition, preconditions and recovery | Blocked route produces an alternate goal or explicit failure |
| motion-planning-lab | Global routes, local trajectories, contacts and feasibility | Reject stale or infeasible plans and replan around a moved obstacle |
| Platform control | Tracking, balance, actuation limits and watchdog | Exercise a platform-specific fallback in simulation |
| robotics-sim | Environment reset, actions, clock, observations and isolated truth | Replay fixed actions twice with pinned seeds and physics |
| robotics-viz | Pose, geometry and scalar recording, future stream viewers | Read back traces without any simulator or estimator installed |

The simulator and recorder now ship independently. The integration
project combines them with SLAM replay through local package overlays.
See [simulation and recording](SIMULATION.md) for ownership and migration.
SLAM installation and CI require no sibling repository.

## 3 · Frames, clocks and contracts

```mermaid
flowchart LR
  M[map] -->|Global correction| O[odom]
  O -->|Continuous estimate| B[base_link]
  B -->|Joint kinematics| H[head]
  H -->|Extrinsics| K[camera optical]
  B --> U[IMU]
  B --> J[LiDAR]
```

Use SI units, right-handed frames, quaternion xyzw and transforms
T_parent_child mapping child coordinates into the parent. A humanoid
head camera needs interpolated joint state at the exposure time.
Camera optical axes follow right, down, forward. Body axes follow
forward, left, up. The transform tree is a robot-specific configuration.

Every envelope carries schema version, episode and source IDs, monotonic
sequence, acquisition and availability times in integer nanoseconds,
clock domain, frame, calibration ID and validity interval. Track simulation
time separately from wall time. Reject unresolvable transforms and clock
resets across episodes. Record model and config hashes with the run.

| Message | Required payload | Failure behavior |
|---|---|---|
| EgoState | Pose, twist, covariance with tangent convention, tracking state, map revision | Suppress global updates on loss, expose local uncertainty |
| Scene | Track IDs, geometry, velocity, uncertainty, visibility, observed free space, unknown mask | Preserve unknown regions and observation ages |
| Forecast | Source scene ID, time grid, weighted joint hypotheses, occupancy, optional candidate plan ID | Expire inconsistent forecasts, retain immediate obstacles |
| Goal | Success test, constraints, priority, cancellation token | Reject invalid preconditions |
| Plan | Start state, feasible time-stamped trajectory, dependencies, expiry | Controller rejects obsolete plans |
| Execution | Applied command, saturation, contact state, faults | Independent monitor requests platform fallback |

A loop closure changes map-to-odom. Preserve continuity in odom, revise
global tracks, and invalidate affected predictions and plans. Store live
changes separately from the immutable reference map. Promote changes only
after independent revisits and a held-out regression check. Preserve the
previous version for rollback.

## 4 · Simulation, replay and evidence

```mermaid
flowchart TB
  A[Dataset replay] --> O[Observation adapter]
  B[Simulation] --> O
  C[Robot drivers] --> O
  O --> D[Robotics runtime]
  D -->|Action in simulation| B
  D -.->|Approved hardware mode| C
  D --> L[Bounded trace writer]
  O --> L
  L --> V[Rerun recording]
  L --> E[Offline evaluator]
  A -->|Held-out labels| E
  B -->|Privileged truth| E
  E --> X[Metrics and manifests]
  X --> Y[Plotly and benchmark site]
  X --> Z[MLflow and offline W&B]
```

Replay checks perception and estimation on identical observations.
Simulation tests the consequences of alternative actions. Hardware starts
in observe-only mode. Ground truth enters only the evaluator. Replace
one module at a time with an explicitly labeled oracle in diagnostic
experiments. Never mix those scores with end-to-end results.

| Backend | First use | State |
|---|---|---|
| [MuJoCo and Gymnasium](SIMULATION.md) | Fast deterministic fixtures on the Mac, contact and policy wiring | Smoke tested |
| [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/index.html) | G1 or H1 locomotion and GPU sensor simulation | Proposed on RTX hosts |
| [ManiSkill](https://maniskill.readthedocs.io/en/latest/) | Manipulation and parallel task evaluation | Proposed |
| [Habitat 3.0](https://aihabitat.org/habitat3/) | Human interaction and household task reasoning | Proposed |
| [Boreas and indoor repeats](MAP_REUSE.md) | Map reuse and recovery under change | Route selection only |

Select by task coverage, licenses, hardware support and reproducible
baselines. A simulated human in a social scenario cannot validate biped
dynamics. Verify robot asset terms separately before use.

## 5 · Build order and release gates

1. Freeze the message contract and one recorded fixture. Store simulation
   seeds, asset and dependency revisions, hashes, transforms and actions.
   Run reset, replay, timestamp and invalid-input checks in CPU CI.
2. Build a corridor map on pass A. Hide simulator truth and localize pass B.
   Introduce moved geometry, people, delayed poses and dropped cameras
   independently. Measure absolute map error without query alignment,
   coverage, false locks, time to recover and map corruption.
3. Add segmentation and tracking, then forecast from measured histories.
   Report occupancy IoU, ID switches, misses and calibration by horizon.
   Compare against constant velocity. Track forecast degradation when
   replacing labeled histories with real detections.
4. Close the loop with a simple planner and an explicit task state machine.
   Test a blocked passage, alternative route and no feasible route. Track
   completion, clearance, contacts, falls and control deadline misses.
   Repeat seeds and hold out layouts before comparing learned policies.
5. Profile on target hardware. Keep fixed-rate control local. Use the Mac
   for orchestration and artifact review, Colab for offline GPU trials and
   RTX hosts for sustained simulation. Disconnect recorders to measure
   overhead. Require platform-specific safety review before actuation.

For a 30 Hz camera, report fraction delivered by the next 33.3 ms deadline,
p50/p95/p99 sensor-to-command time and longest late streak. The L4 hybrid
replay exceeded 39 FPS unpaced but missed 314 of 797 paced deadlines.
A faster average alone cannot clear the control gate.
