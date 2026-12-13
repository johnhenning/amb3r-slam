"""A causal local ENU reference filter, with estimates sampled at GNSS timestamps."""

import numpy as np

from .contracts import Array, JsonObject
from .experiments import Trajectory
from .inertial import ErrorStateFilter
from .sensors import Gnss, Imu, Packet, Rig


class GnssIns:
    """Initialize the supplied state at the first IMU time. Body frame equals IMU."""

    def __init__(
        self, rig: Rig, estimator: ErrorStateFilter, *, max_gap_ns: int, gate: float | None = None
    ) -> None:
        if sorted(c.kind for c in rig.values()) != ["gnss", "imu"] or max_gap_ns <= 0:
            raise ValueError("Expected a GNSS antenna and an IMU, with positive max gap")
        for c in rig.values():
            if c.kind == "imu" and not np.allclose(c.body_from_sensor, np.eye(4)):
                raise ValueError("The IMU must define the body frame")
        self.rig = rig
        self.estimator = estimator
        self.max_gap_ns = max_gap_ns
        self.gate = gate
        self.last_imu: tuple[int, Imu] | None = None
        self.time: int | None = None
        self.poses: list[Array] = []
        self.stamps: list[float] = []
        self.diagnostics: JsonObject = {"accepted": 0, "rejected": 0, "before_imu": 0}
        self.online: Trajectory | None = None
        self.closed = False

    def push(self, packet: Packet) -> None:
        if self.closed or self.online is not None:
            raise RuntimeError("Filter is closed")
        packet.validate(self.rig)
        now = packet.time_ns(self.rig)
        z = packet.value
        if self.time is not None and now < self.time:
            raise ValueError("Time reversal")
        if self.last_imu is not None and self.time is not None:
            if now - self.last_imu[0] > self.max_gap_ns:
                raise ValueError("Stale IMU")
            if now > self.time:
                self.estimator.predict(self.last_imu[1], (now - self.time) * 1e-9)
        self.time = now
        if isinstance(z, Imu):
            self.last_imu = (now, z)
            return
        if not isinstance(z, Gnss):
            raise ValueError("Expected GNSS")
        if self.last_imu is None:
            self.diagnostics["before_imu"] += 1
            return
        mount = self.rig[packet.sensor].body_from_sensor
        nis, accepted = self.estimator.update_position(
            z.enu, z.covariance, gate=self.gate, lever_arm=mount[:3, 3]
        )
        self.diagnostics["accepted" if accepted else "rejected"] += 1
        self.diagnostics["last_nis"] = nis
        state = self.estimator.state
        pose = np.eye(4)
        pose[:3, :3] = state.R
        pose[:3, 3] = state.p
        self.poses.append(pose @ mount)
        self.stamps.append(now / 1e9)

    def finish(self) -> Trajectory:
        if self.closed or self.online is not None:
            raise RuntimeError("Filter is closed")
        times = np.asarray(self.stamps)
        trajectory = Trajectory(times, np.asarray(self.poses))
        trajectory.validate(times)
        self.online = trajectory
        return trajectory

    def close(self) -> None:
        self.closed = True
