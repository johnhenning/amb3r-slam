"""Deterministic model and trajectory doubles for orchestration tests."""

from collections.abc import Sequence

import numpy as np

from slam_lab.experiments import Trajectory
from slam_lab.types import Frame, Reconstruction


class OracleModel:
    def reconstruct(self, frames: Sequence[Frame], reference: int = 0) -> Reconstruction:
        ids = np.array([f.index for f in frames])
        poses = np.repeat(np.eye(4)[None], len(frames), 0)
        poses[:, 0, 3] = 0.03 * ids
        poses[:, 1, 3] = 0.02 * np.sin(ids * 0.4)
        poses = np.linalg.inv(poses[reference]) @ poses
        k = np.array([[32.0, 0, 15.5], [0, 32, 15.5], [0, 0, 1.0]])
        return Reconstruction(
            poses,
            np.full((len(frames), 32, 32), 3.0),
            np.ones((len(frames), 32, 32)),
            np.repeat(k[None], len(frames), 0),
        )


class DummyApproach:
    def __init__(self, fail: bool = False) -> None:
        self.frames: list[Frame] = []
        self.closed = False
        self.fail = fail

    def push(self, frame: Frame) -> None:
        assert frame.depth is None and frame.intrinsics is None
        if self.fail:
            raise RuntimeError("intentional failure")
        self.frames.append(frame)

    def finish(self) -> Trajectory:
        poses = np.repeat(np.eye(4)[None], len(self.frames), axis=0)
        poses[:, 0, 3] = np.arange(len(self.frames))
        poses[:, 1, 3] = np.arange(len(self.frames)) ** 2
        return Trajectory(np.array([f.timestamp for f in self.frames]), poses)

    def close(self) -> None:
        self.closed = True
