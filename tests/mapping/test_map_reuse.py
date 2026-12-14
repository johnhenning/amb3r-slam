import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from slam_lab.experiments import Trajectory
from slam_lab.map_reuse import score_query


def track(*stamps: float) -> Trajectory:
    return Trajectory(np.array(stamps), np.repeat(np.eye(4)[None], len(stamps), axis=0))


def test_unaligned_revisit_and_recovery() -> None:
    reference = track(0, 1, 2, 3, 4, 5, 7, 9, 13)
    estimates = track(0, 2, 3, 4, 5, 7, 9)
    estimates.poses[1, 0, 3] = 1
    estimates.poses[2, :3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    score = score_query(
        reference,
        estimates,
        translation_m=0.1,
        rotation_deg=5,
        confident=np.array([True, True, False, True, True, True, True]),
        available_s=estimates.timestamps + 0.03,
    )
    assert score.coverage == 7 / 9
    assert score.recall == 5 / 9
    assert score.translation_rmse_m == pytest.approx(1 / np.sqrt(7))
    assert score.rotation_rmse_deg == pytest.approx(90 / np.sqrt(7))
    assert score.confident_false_fixes == 1
    assert score.sustained_fix_s == 7
    assert score.longest_outage_s == 3
    assert score.longest_outage_samples == 3
    assert score.pose_age_p95_s == pytest.approx(0.03)


def test_complete_loss_and_isolated_fix() -> None:
    reference = track(2, 4, 5)
    score = score_query(reference, track(), translation_m=0.1, rotation_deg=5)
    assert score.coverage == score.recall == 0
    assert score.translation_rmse_m is score.rotation_rmse_deg is None
    assert score.confident_false_fixes is score.sustained_fix_s is score.pose_age_p95_s is None
    assert score.longest_outage_s == 3
    assert score.longest_outage_samples == 3
    assert (
        score_query(
            reference, track(4), translation_m=0.1, rotation_deg=1, consecutive=1
        ).sustained_fix_s
        == 2
    )
    with pytest.raises(ValueError):
        track(4).validate(reference.timestamps)


def test_reject_wrong_clocks_and_nonrigid_poses() -> None:
    ref = track(1, 2, 3)
    invalid = track(2)
    invalid.poses[0, 0, 0] = 2
    for bad in [invalid, track(1.1), track(3, 2), track(1, 1)]:
        with pytest.raises(ValueError):
            score_query(ref, bad, translation_m=1, rotation_deg=1)
    with pytest.raises(ValueError):
        score_query(ref, track(2), translation_m=1, rotation_deg=1, available_s=np.array([1.9]))
    with pytest.raises(ValueError):
        score_query(ref, track(2), translation_m=1, rotation_deg=1, confident=np.array([1]))
