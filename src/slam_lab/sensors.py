"""Calibrated, asynchronous observations. T_body_sensor maps sensor to body."""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from .contracts import Array, JsonObject
from .experiments import SlamApproach, Trajectory
from .types import Frame

type Kind = Literal["rgb", "rgbd", "stereo", "imu", "lidar", "gnss", "events"]


@dataclass(frozen=True)
class Calibration:
    kind: Kind
    body_from_sensor: Array
    clock: str
    offset_ns: int  # replay time = device time + offset
    intrinsics: Array | None = None
    size: tuple[int, int] | None = None  # width, height
    right: Calibration | None = None  # hardware-synchronized stereo
    distortion: tuple[float, ...] = ()  # OpenCV radtan

    def __post_init__(self) -> None:
        t = self.body_from_sensor
        if (
            not self.clock
            or type(self.offset_ns) is not int
            or self.kind not in ("rgb", "rgbd", "stereo", "imu", "lidar", "gnss", "events")
        ):
            raise ValueError("Invalid clock or modality")
        if (
            t.shape != (4, 4)
            or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(t[:3, :3]) < 0
        ):
            raise ValueError("Expected rigid body_from_sensor")
        if self.kind in ("rgb", "rgbd", "stereo", "events"):
            k = self.intrinsics
            if (
                k is None
                or k.shape != (3, 3)
                or not np.isfinite(k).all()
                or min(k[0, 0], k[1, 1]) <= 0
                or not np.allclose(k[2], [0, 0, 1])
                or self.size is None
                or min(self.size) <= 0
            ):
                raise ValueError("Invalid camera calibration")
            if len(self.distortion) not in (0, 4, 5) or not np.isfinite(self.distortion).all():
                raise ValueError("Invalid radtan coefficients")
        if self.kind == "stereo":
            r = self.right
            if (
                r is None
                or r.kind != "rgb"
                or r.clock != self.clock
                or r.offset_ns != self.offset_ns
                or np.allclose(t[:3, 3], r.body_from_sensor[:3, 3])
            ):
                raise ValueError("Stereo requires synchronized right calibration and baseline")
        elif self.right is not None:
            raise ValueError("Unexpected right calibration")


@dataclass(frozen=True)
class RGB:
    image: Array


@dataclass(frozen=True)
class RGBD:
    """Registered RGB and optical depth in metres, zero for missing returns."""

    image: Array
    depth: Array
    depth_stamp_ns: int


@dataclass(frozen=True)
class Stereo:
    left: Array
    right: Array


@dataclass(frozen=True)
class Imu:
    gyro: Array  # rad/s
    accel: Array  # specific force in m/s^2


@dataclass(frozen=True)
class Lidar:
    xyz: Array  # sensor frame, meters
    offsets_ns: Array  # from scan start
    rings: Array | None = None  # channel per point for spinning LiDAR


@dataclass(frozen=True)
class Gnss:
    enu: Array  # local east, north, up in meters relative to a fixed origin
    covariance: Array  # m^2


@dataclass(frozen=True)
class Events:
    xy: Array
    polarity: Array  # signed -1 or +1
    offsets_ns: Array


type Observation = RGB | RGBD | Stereo | Imu | Lidar | Gnss | Events
type Rig = Mapping[str, Calibration]


@dataclass(frozen=True)
class Packet:
    sensor: str
    stamp_ns: int  # device clock
    value: Observation

    def time_ns(self, rig: Rig) -> int:
        return self.stamp_ns + rig[self.sensor].offset_ns

    def validate(self, rig: Rig) -> None:
        if self.sensor not in rig or type(self.stamp_ns) is not int:
            raise ValueError("Unknown sensor or invalid timestamp")
        c = rig[self.sensor]
        v = self.value
        if type(v).__name__.lower() != c.kind:
            raise ValueError("Packet modality mismatch")

        def image(x: Array, camera: Calibration) -> None:
            if camera.size is None or x.dtype != np.uint8 or x.shape != (*camera.size[::-1], 3):
                raise ValueError("Expected calibrated HWC RGB uint8")

        if isinstance(v, RGB):
            image(v.image, c)
        elif isinstance(v, RGBD):
            image(v.image, c)
            if (
                type(v.depth_stamp_ns) is not int
                or v.depth.shape != v.image.shape[:2]
                or v.depth.dtype.kind != "f"
                or not np.isfinite(v.depth).all()
                or np.any(v.depth < 0)
            ):
                raise ValueError("Expected registered metric depth and acquisition time")
        elif isinstance(v, Stereo):
            assert c.right is not None
            image(v.left, c)
            image(v.right, c.right)
        elif isinstance(v, Imu):
            if any(a.shape != (3,) or not np.isfinite(a).all() for a in (v.gyro, v.accel)):
                raise ValueError("Invalid IMU sample")
        elif isinstance(v, Gnss):
            p = v.covariance
            if (
                v.enu.shape != (3,)
                or not np.isfinite(v.enu).all()
                or p.shape != (3, 3)
                or not np.isfinite(p).all()
                or not np.allclose(p, p.T)
                or np.linalg.eigvalsh(p).min() < 0
            ):
                raise ValueError("Invalid GNSS fix")
        else:
            offsets = v.offsets_ns
            n = offsets.size
            if (
                not n
                or offsets.shape != (n,)
                or offsets.dtype.kind not in "iu"
                or offsets[0] < 0
                or np.any(offsets[1:] < offsets[:-1])
            ):
                raise ValueError("Invalid point/event offsets")
            if isinstance(v, Lidar):
                if v.xyz.shape != (n, 3) or not np.isfinite(v.xyz).all():
                    raise ValueError("Invalid LiDAR points")
                if v.rings is not None and (
                    v.rings.shape != (n,)
                    or v.rings.dtype.kind not in "iu"
                    or np.any(v.rings < 0)
                    or np.any(v.rings > 65535)
                ):
                    raise ValueError("Invalid LiDAR channels")
            elif (
                v.xy.shape != (n, 2)
                or v.xy.dtype.kind not in "iu"
                or np.any(v.xy < 0)
                or np.any(v.xy >= np.asarray(c.size))
                or v.polarity.shape != (n,)
                or not np.isin(v.polarity, [-1, 1]).all()
            ):
                raise ValueError("Invalid event coordinates or polarity")


class SensorApproach(Protocol):
    def push(self, packet: Packet) -> None: ...
    def finish(self) -> Trajectory: ...
    def close(self) -> None: ...


def replay(
    rig: Rig, streams: Mapping[str, Iterable[Packet]], supported: set[Kind], required: set[Kind]
) -> Iterator[Packet]:
    """Merge by corrected packet start, then IMU first, then sensor ID. Never interpolate."""
    kinds = {c.kind for c in rig.values()}
    if not rig or set(streams) != set(rig) or not required <= kinds <= supported:
        raise ValueError("Missing or unsupported sensor stream")

    def checked(name: str) -> Iterator[tuple[int, bool, str, Packet]]:
        last = None
        for packet in streams[name]:
            packet.validate(rig)
            t = packet.time_ns(rig)
            if packet.sensor != name or (last is not None and t <= last):
                raise ValueError("Wrong stream or unordered timestamp")
            last = t
            yield t, rig[name].kind != "imu", name, packet
        if last is None:
            raise ValueError(f"Empty stream {name}")

    for _, _, _, packet in heapq.merge(*(checked(name) for name in sorted(rig))):
        yield packet


class RGBBridge:
    """Send calibrated packets to an existing RGB-only implementation."""

    def __init__(self, rig: Rig, method: SlamApproach) -> None:
        if len(rig) != 1 or next(iter(rig.values())).kind != "rgb":
            raise ValueError("Expected a single RGB stream")
        self.rig, self.method, self.index = rig, method, 0
        self.execution_mode = getattr(method, "execution_mode", "in-process")
        if hasattr(method, "revision"):
            self.revision = getattr(method, "revision")

    @property
    def online(self) -> Trajectory | None:
        return getattr(self.method, "online", None)

    @property
    def diagnostics(self) -> JsonObject:
        return getattr(self.method, "diagnostics", {})

    def push(self, packet: Packet) -> None:
        packet.validate(self.rig)
        if not isinstance(packet.value, RGB):
            raise ValueError("Expected RGB")
        self.method.push(Frame(self.index, packet.time_ns(self.rig) / 1e9, packet.value.image))
        self.index += 1

    def finish(self) -> Trajectory:
        return self.method.finish()

    def close(self) -> None:
        self.method.close()
