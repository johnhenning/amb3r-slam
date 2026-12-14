import numpy as np
import pytest

from slam_lab.streams.pose_channel import LatestPose


def test_overwrite_loss_and_expiration() -> None:
    pytest.importorskip("robotics_transport")
    now = 0
    channel = LatestPose(10, clock=lambda: now)
    frame = np.eye(4)
    channel(0, 1.0, frame)
    channel(1, 1.1, None)
    assert channel.stats()["overwritten"] == 1
    message = channel.take()
    assert message is not None and message.index == 1 and message.pose is None
    now = 10
    channel(2, 1.2, frame)
    frame[0, 3] = 1.0
    message = channel.take()
    assert message is not None and message.measurement_s == 1.2
    assert message.received_ns == 10 and message.pose is not None
    np.testing.assert_array_equal(message.pose, np.eye(4))
    channel(3, 1.3, frame)
    now = 21
    assert channel.take() is None
    assert channel.stats()["expired"] == 1
    channel.close()
    assert channel.stats()["closed"]
