"""Optional latest-value fanout from live native replay to a slower consumer."""

import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

import numpy as np

from ..contracts import Array


@dataclass(frozen=True)
class PoseMessage:
    index: int
    measurement_s: float
    received_ns: int
    pose: Array | None


class LatestPose:
    """Inject as DualPlan.on_pose. Expiration is measured from IPC receipt.

    Camera timestamps may use a different epoch. Keep them in the payload.
    No consumer acknowledgement is required on the odometry path. Use a
    separate instance per consumer, with one producer and one reader.
    """

    def __init__(
        self, max_residence_ns: int, *, clock: Callable[[], int] = time.monotonic_ns
    ) -> None:
        self.clock = clock
        self._queue = import_module("robotics_transport").Mailbox(
            "latest", 1, 136, max_residence_ns
        )

    def __call__(self, index: int, stamp: float, pose: Array | None) -> None:
        received = self.clock()
        if not np.isfinite(stamp):
            raise ValueError("Nonfinite camera time")
        payload = struct.pack("<d", stamp)
        if pose is not None:
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError("Invalid pose")
            payload += np.asarray(pose, dtype="<f8").tobytes()
        # A missing pose overwrites any previous valid estimate immediately.
        if not self._queue.send(index, received, received, payload):
            raise RuntimeError("Unexpected backpressure from latest-value mailbox")

    def take(self) -> PoseMessage | None:
        message = self._queue.receive(self.clock())
        if message is None:
            return None
        index, received, _, payload = message
        stamp = struct.unpack_from("<d", payload)[0]
        pose = None if len(payload) == 8 else np.frombuffer(payload, "<f8", offset=8).reshape(4, 4)
        return PoseMessage(index, stamp, received, pose)

    def stats(self) -> dict[str, int]:
        return self._queue.stats()

    def close(self) -> None:
        self._queue.close()
