"""Native 2Fast-2Lamaa IMU scan odometry. Outputs world-from-LiDAR at scan start."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..benchmark import sha256_file
from ..experiments import Trajectory
from ..sensors import Imu, Lidar, Packet, Rig
from .external import run_child, verify_checkout


class FastLamaa:
    revision = "fbeb70b3d658e955400f36272253ac403cf50652"
    execution_mode = "offline-subprocess"

    def __init__(
        self, output: Path, rig: Rig, checkout: Path, binary: Path, timeout: float = 120
    ) -> None:
        verify_checkout(checkout, self.revision)
        if sorted(c.kind for c in rig.values()) != ["imu", "lidar"]:
            raise ValueError("Require one IMU and one spinning LiDAR")
        if not np.allclose(
            next(c.body_from_sensor for c in rig.values() if c.kind == "imu"), np.eye(4)
        ):
            raise ValueError("IMU must define body")
        self.rig = rig
        self.mount = next(c.body_from_sensor for c in rig.values() if c.kind == "lidar")
        self.binary = binary.resolve(strict=True)
        self.diagnostics = {"binary_sha256": sha256_file(self.binary)}
        self.output = output.resolve()
        self.timeout = timeout
        self.output.mkdir(parents=True, exist_ok=False)
        self.imu = (output / "imu.txt").open("w")
        self.scans = (output / "scans.txt").open("w")
        print(
            *self.mount[:3, 3],
            *Rotation.from_matrix(self.mount[:3, :3]).as_rotvec(),
            file=self.scans,
        )
        self.stamps: list[int] = []
        self.first_imu: int | None = None
        self.last_imu: int | None = None
        self.last_point = -1

    def push(self, packet: Packet) -> None:
        if self.imu.closed:
            raise RuntimeError("Closed adapter")
        packet.validate(self.rig)
        t = packet.time_ns(self.rig)
        z = packet.value
        if t < 0:
            raise ValueError("Expected nonnegative timestamps")
        if isinstance(z, Imu):
            if self.first_imu is None:
                self.first_imu = t
            self.last_imu = t
            print(t, *z.gyro, *z.accel, file=self.imu)
        elif isinstance(z, Lidar) and z.rings is not None:
            if t <= self.last_point or int(z.offsets_ns[-1]) >= 2**53:
                raise ValueError("Overlapping or invalid scans")
            self.last_point = t + int(z.offsets_ns[-1])
            self.stamps.append(t)
            print(t, len(z.xyz), file=self.scans)
            np.savetxt(
                self.scans,
                np.column_stack([z.xyz, z.offsets_ns, z.rings]),
                fmt="%.17g %.17g %.17g %d %d",
            )
        else:
            raise ValueError("Require per-point LiDAR rings or IMU")

    def close(self) -> None:
        self.imu.close()
        self.scans.close()

    def finish(self) -> Trajectory:
        if self.imu.closed:
            raise RuntimeError("Closed adapter")
        print(-1, file=self.scans)
        self.close()
        if len(self.stamps) < 3 or self.first_imu is None or self.last_imu is None:
            raise ValueError("Need IMU and three or more scans")
        period = (self.stamps[-1] - self.stamps[0]) // (len(self.stamps) - 1)
        if self.first_imu > self.stamps[0] or self.last_imu <= max(
            self.last_point, self.stamps[-1] + period
        ):
            raise ValueError(
                "IMU must bracket the scans including one scan period after the last start"
            )
        run_child([str(self.binary)], self.output, self.output / "upstream.log", self.timeout)
        with (self.output / "poses.txt").open() as stream:
            records = [line.split() for line in stream]
        if any(len(row) != 7 for row in records) or [int(r[0]) for r in records] != self.stamps:
            raise ValueError("Incomplete or misaligned scan estimates")
        xyzrot = np.asarray([r[1:] for r in records], dtype=float)
        body = np.repeat(np.eye(4)[None], len(records), axis=0)
        body[:, :3, :3] = Rotation.from_rotvec(xyzrot[:, 3:]).as_matrix()
        body[:, :3, 3] = xyzrot[:, :3]
        times = np.array([t / 1e9 for t in self.stamps])
        result = Trajectory(times, body @ self.mount)
        result.validate(times)
        return result
