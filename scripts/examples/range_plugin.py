"""Example provider for a depth-range ablation without changing replay code."""

import hashlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from slam_lab.contracts import JsonObject
from slam_lab.methods import Method
from slam_lab.rgbd import RGBDOdometry
from slam_lab.sensors import RGBD, Packet, Rig


class NearField(RGBDOdometry):
    def __init__(self, rig: Rig, limit: float) -> None:
        super().__init__(rig)
        self.limit = limit

    def push(self, packet: Packet) -> None:
        observation = packet.value
        if not isinstance(observation, RGBD):
            raise ValueError("Expected registered RGB-D")
        z = observation.depth
        filtered = replace(observation, depth=np.where(z <= self.limit, z, 0))
        super().push(replace(packet, value=filtered))


def create(output: Path, rig: Rig | None, config: JsonObject) -> NearField:
    limit = config.get("range_m", 3.0)
    if rig is None or config.keys() - {"range_m"}:
        raise ValueError("Expected RGB-D rig and optional range_m")
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("Expected positive finite range_m")
    return NearField(rig, limit)


def provide() -> Method:
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return Method("near-field", revision, "tum-rgbd", create)
