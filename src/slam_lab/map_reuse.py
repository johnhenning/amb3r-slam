"""Evaluate a query against a frozen map, without fitting any query transform."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import Array
from .experiments import Trajectory


@dataclass(frozen=True)
class LocalizationScore:
    inputs: int
    estimates: int
    coverage: float
    recall: float
    translation_rmse_m: float | None
    rotation_rmse_deg: float | None
    confident_false_fixes: int | None
    sustained_fix_s: float | None
    longest_outage_s: float
    longest_outage_samples: int
    pose_age_p95_s: float | None


def score_query(
    reference: Trajectory,
    estimates: Trajectory,
    *,
    translation_m: float,
    rotation_deg: float,
    consecutive: int = 3,
    confident: Array | None = None,
    available_s: Array | None = None,
) -> LocalizationScore:
    """Use one reference per query input. Both streams must use the frozen map frame."""
    if not (0 <= translation_m < np.inf and 0 <= rotation_deg <= 180):
        raise ValueError("Invalid translation or rotation gate")
    if type(consecutive) is not int or consecutive < 1:
        raise ValueError("Expected a positive number of consecutive samples")
    times = np.asarray(reference.timestamps, dtype=float)
    reference.validate_samples(times)
    if not len(times):
        raise ValueError("Missing query inputs")
    estimates.validate_samples(times)
    stamps = np.asarray(estimates.timestamps, dtype=float)
    indices = np.searchsorted(times, stamps)
    n = len(stamps)
    correct = np.zeros(len(times), dtype=bool)
    translation_rmse = rotation_rmse = None
    if n:
        truth = np.asarray(reference.poses, dtype=float)[indices]
        poses = np.asarray(estimates.poses, dtype=float)
        distance = np.linalg.norm(truth[:, :3, 3] - poses[:, :3, 3], axis=1)
        residual = truth[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3]
        degrees = np.rad2deg(Rotation.from_matrix(residual).magnitude())
        correct[indices] = (distance <= translation_m) & (degrees <= rotation_deg)
        translation_rmse = float(np.sqrt(np.mean(distance**2)))
        rotation_rmse = float(np.sqrt(np.mean(degrees**2)))

    false_fixes = None
    if confident is not None:
        flags = np.asarray(confident)
        if flags.shape != (n,) or flags.dtype != np.bool_:
            raise ValueError("Expected one boolean confidence flag per estimate")
        false_fixes = int(np.count_nonzero(flags & ~correct[indices]))
    age = None
    if available_s is not None:
        ready = np.asarray(available_s, dtype=float)
        if ready.shape != (n,) or not np.isfinite(ready).all() or np.any(ready < stamps):
            raise ValueError("Expected one causal availability timestamp per estimate")
        if n:
            age = float(np.percentile(ready - stamps, 95))

    # Outages begin at the first failed sample and end at the next success.
    # Censor trailing outages at the final input timestamp.
    fix = None
    longest = 0.0
    max_lost = streak = lost = 0
    for i, success in enumerate(correct):
        if success:
            streak += 1
            if fix is None and streak == consecutive:
                fix = float(times[i] - times[0])
            lost = 0
        else:
            streak = 0
            lost += 1
            max_lost = max(max_lost, lost)
            end = min(i + 1, len(times) - 1)
            longest = max(longest, float(times[end] - times[i - lost + 1]))
    return LocalizationScore(
        inputs=len(times),
        estimates=n,
        coverage=n / len(times),
        recall=float(correct.mean()),
        translation_rmse_m=translation_rmse,
        rotation_rmse_deg=rotation_rmse,
        confident_false_fixes=false_fixes,
        sustained_fix_s=fix,
        longest_outage_s=longest,
        longest_outage_samples=max_lost,
        pose_age_p95_s=age,
    )
