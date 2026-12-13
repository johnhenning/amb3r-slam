"""Import saved LiDAR-inertial estimates and deskew scans in calibrated coordinates."""

import csv
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .contracts import Array
from .experiments import Trajectory
from .sensors import Calibration, Lidar


def read_body_trajectory(path: Path, method: Literal["voxel-slam", "2fast2lamaa"]) -> Trajectory:
    """Read native scan-end poses in the body frame. No inferred online/final status."""
    if method == "voxel-slam":
        rows = np.loadtxt(path, ndmin=2)
        if (
            rows.shape[1] != 26
            or not np.isfinite(rows).all()
            or not np.allclose(np.linalg.norm(rows[:, 4:8], axis=1), 1, atol=1e-5)
        ):
            raise ValueError("Expected Voxel-SLAM alidarState.txt")
        times = rows[:, 0]
        rotation = Rotation.from_quat(rows[:, 4:8])
    elif method == "2fast2lamaa":
        with path.open() as stream:
            reader = csv.reader(stream, skipinitialspace=True)
            if next(reader, None) != ["timestamp", "x", "y", "z", "r0", "r1", "r2"]:
                raise ValueError("Expected gp_map trajectory.csv header")
            records = list(reader)
        if not records or any(len(r) != 7 for r in records):
            raise ValueError("Invalid gp_map rows")
        times = np.array([int(r[0]) / 1e9 for r in records])
        rows = np.asarray(records, dtype=float)
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite gp_map trajectory")
        rotation = Rotation.from_rotvec(rows[:, 4:7])
    else:
        raise ValueError("Unknown LiDAR method")
    poses = np.repeat(np.eye(4)[None], len(times), axis=0)
    poses[:, :3, :3] = rotation.as_matrix()
    poses[:, :3, 3] = rows[:, 1:4]
    trajectory = Trajectory(times, poses)
    trajectory.validate(times)
    return trajectory


def deskew(
    scan: Lidar, calibration: Calibration, knot_offsets_ns: Array, world_from_body: Array
) -> Array:
    """Transform each point into scan-start LiDAR using estimated motion knots only."""
    from .sensors import Packet

    if calibration.kind != "lidar":
        raise ValueError("Need LiDAR extrinsics")
    Packet("scan", 0, scan).validate({"scan": calibration})
    t = np.asarray(knot_offsets_ns, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 2
        or np.any(np.diff(t) <= 0)
        or t[0] != 0
        or t[-1] < scan.offsets_ns[-1]
        or not np.isfinite(t).all()
    ):
        raise ValueError("Motion must span the entire scan from zero")
    # Validate two or more rigid knots independently of the three-pose evaluator minimum.
    poses = np.asarray(world_from_body)
    if (
        poses.shape != (len(t), 4, 4)
        or not np.isfinite(poses).all()
        or not np.allclose(poses[:, 3], [0, 0, 0, 1])
    ):
        raise ValueError("Invalid body poses")
    r = poses[:, :3, :3]
    if not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-6) or not np.allclose(
        np.linalg.det(r), 1
    ):
        raise ValueError("Expected rigid knots")
    offsets = scan.offsets_ns.astype(float)
    motion = Slerp(t, Rotation.from_matrix(r))(offsets)
    translation = np.column_stack([np.interp(offsets, t, axis) for axis in poses[:, :3, 3].T])
    b = calibration.body_from_sensor
    world = motion.apply(scan.xyz @ b[:3, :3].T + b[:3, 3]) + translation
    start = poses[0] @ b
    return (world - start[:3, 3]) @ start[:3, :3]
