# Simulation and recording

Two independent Python 3.12 packages live in the uv workspace.
Install either from libs/robotics_sim or libs/robotics_viz in another project.
Neither imports SLAM or the other package. The optional sim extra installs
both here. The pinned PyArrow and Rerun versions work with NumPy 1.26.

```sh
uv sync --locked --extra sim
uv run --no-sync pytest -q tests/test_robotics.py
uv run --no-sync python scripts/record_robotics.py humanoid reports/humanoid.rrd
uv run --no-sync python scripts/record_robotics.py corridor reports/corridor.rrd
uv run --no-sync python scripts/record_robotics.py replay reports/hybrid.rrd \
  --run path/to/trial --alignment sim3
uv run --no-sync rerun rrd verify reports/humanoid.rrd
uv run --no-sync rerun reports/humanoid.rrd
```

Choose new output paths. Headless recording works independently of the
native viewer. The humanoid example runs [Gymnasium Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/)
with zero actions and seed zero until termination or the step cap. It
visualizes approximate capsule centerlines and contact counts. The body
falls. Pass a callable to robotics_sim.humanoid to test other actions.
Close the iterator when breaking early.

The corridor uses MuJoCo ray intersections at scripted 30 Hz poses.
Blue points show the original map, orange the current scan after a box
moves and green the sensor. No localization or collision avoidance is
involved. Neither demo needs a display, a trained policy or GPU rendering.

Replay reads reference.tum, trajectory.tum and optional trajectory_online.tum.
Blue is reference, green final and orange online. Time is seconds relative
to the first reference. Static paths show the full history, including gaps
joined by lines. Errors are logged at matched times within 20 ms. Alignment
defaults to none. Optional se3 or sim3 fits each estimate stream separately
using the entire matched trajectory. This is a retrospective view. Never
use it as a causal pose stream. Z-up is a display convention only.
