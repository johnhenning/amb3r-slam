"""Metric RGB-D odometry by fitting the motion of tracked 3D points."""

import cv2
import numpy as np

from .contracts import Array
from .experiments import Trajectory
from .geometry import robust_align
from .sensors import RGBD, Packet, Rig


def _lift(uv: Array, depth: Array, k: Array) -> Array:
    x, y = np.rint(uv).astype(int).T
    z = depth[y, x]
    return np.column_stack(((uv - k[:2, 2]) / k.diagonal()[:2] * z[:, None], z))


def _motion(a: Array, b: Array, old: Array, new: Array, k: Array) -> Array | None:
    """Fit previous-from-current using depth in both frames."""
    p = cv2.goodFeaturesToTrack(a, 300, 0.01, 9)
    if p is None or len(p) < 15:
        return None
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, np.empty_like(p))
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, q, np.empty_like(q))
    uv = q.reshape(-1, 2)
    mask = (
        (ok.ravel() != 0)
        & (reverse.ravel() != 0)
        & (np.linalg.norm((back - p).reshape(-1, 2), axis=1) < 1)
    )
    mask &= ((uv >= 0) & (uv <= np.array(b.shape[::-1]) - 1)).all(axis=1)
    previous = _lift(p.reshape(-1, 2)[mask], old, k)
    current = _lift(uv[mask], new, k)
    valid = (previous[:, 2] > 0) & (current[:, 2] > 0)
    if valid.sum() < 15:
        return None
    source, target = current[valid], previous[valid]
    try:
        fit = robust_align(source, target, with_scale=False)
    except ValueError:
        return None
    support = np.linalg.norm(fit.points(source) - target, axis=1) < 0.05
    if support.sum() < max(15, len(source) / 2):
        return None
    return fit.pose(np.eye(4))


class RGBDOdometry:
    """One calibrated stream. Anchor on the last successful pose across losses."""

    def __init__(self, rig: Rig) -> None:
        if len(rig) != 1:
            raise ValueError("Expected one RGB-D stream")
        camera = next(iter(rig.values()))
        if camera.kind != "rgbd" or camera.distortion or camera.intrinsics is None:
            raise ValueError("Expected registered pinhole RGB-D calibration")
        if camera.intrinsics[0, 1] or camera.intrinsics[1, 0]:
            raise ValueError("Expected zero-skew intrinsics")
        self.k = camera.intrinsics
        self.rig = rig
        self.anchor: tuple[Array, Array] | None = None
        self.times: list[float] = []
        self.poses: list[Array] = []
        self.last: int | None = None
        self.closed = False

    def push(self, packet: Packet) -> None:
        if self.closed:
            raise RuntimeError("Closed odometry stream")
        packet.validate(self.rig)
        frame = packet.value
        assert isinstance(frame, RGBD)
        stamp = packet.time_ns(self.rig)
        if self.last is not None and stamp <= self.last:
            raise ValueError("Unordered frames")
        if abs(packet.stamp_ns - frame.depth_stamp_ns) > 20_000_000:
            raise ValueError("Depth skew exceeds 20 ms")
        self.last = stamp
        if np.count_nonzero(frame.depth) < 15:
            return
        gray = cv2.cvtColor(frame.image, cv2.COLOR_RGB2GRAY)
        if self.anchor is None:
            initial = cv2.goodFeaturesToTrack(gray, 300, 0.01, 9)
            if (
                initial is None
                or np.count_nonzero(_lift(initial.reshape(-1, 2), frame.depth, self.k)[:, 2]) < 15
            ):
                return
            pose = np.eye(4)
        else:
            image, depth = self.anchor
            motion = _motion(image, gray, depth, frame.depth, self.k)
            if motion is None:
                return
            pose = self.poses[-1] @ motion
        self.anchor = (gray, frame.depth)
        self.times.append(stamp / 1e9)
        self.poses.append(pose)

    def finish(self) -> Trajectory:
        return Trajectory(np.asarray(self.times), np.asarray(self.poses).reshape(-1, 4, 4))

    def close(self) -> None:
        self.anchor = None
        self.closed = True
