import numpy as np
import pytest

from slam_lab.rgbd_gaps import depth_outages, pose_gaps


def test_periodic_dropout_includes_partial_final_period() -> None:
    times = np.arange(10) * 0.25
    present = ~depth_outages(10, 2, 4)
    np.testing.assert_array_equal(np.flatnonzero(present), [2, 3, 6, 7])
    assert pose_gaps(times, present) == {
        "frames": 10,
        "poses": 4,
        "fraction": 0.4,
        "leading_missing": 2,
        "trailing_missing": 2,
        "longest_missing": 2,
        "leading_s": 0.5,
        "trailing_s": 0.5,
        "max_interpose_s": 0.75,
        "source_span_s": 2.25,
    }
    assert pose_gaps(times, ~depth_outages(10, 0, 4))["longest_missing"] == 0
    with pytest.raises(ValueError):
        depth_outages(10, 4, 4)


def test_missing_and_irregular_pose_samples() -> None:
    times = np.array([1.0, 1.1, 2.0, 3.0])
    empty = pose_gaps(times, np.zeros(4, bool))
    assert empty["longest_missing"] == 4 and empty["max_interpose_s"] is None
    gap = pose_gaps(times, np.array([True, False, False, True]))
    assert gap["max_interpose_s"] == 2 and gap["longest_missing"] == 2
    with pytest.raises(ValueError):
        pose_gaps(times[::-1], np.ones(4, bool))
