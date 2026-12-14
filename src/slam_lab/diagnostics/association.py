"""Separate landmark association evaluation, invariant to arbitrary map IDs."""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from ..contracts import Array


def association_scores(
    truth: list[int], predicted: list[int | None]
) -> dict[str, float | int | None]:
    """Pair precision and recall on known observations. None means unassigned."""
    if not truth or len(truth) != len(predicted):
        raise ValueError("Expected paired observation IDs")
    pairs = [(a, b) for a, b in zip(truth, predicted, strict=True) if b is not None]

    def choose2(counts: list[int]) -> int:
        return sum(n * (n - 1) // 2 for n in counts)

    tp = choose2(list(Counter(pairs).values()))
    positives = choose2(list(Counter(b for a, b in pairs).values()))
    actual = choose2(list(Counter(truth).values()))
    return {
        "assigned_fraction": len(pairs) / len(truth),
        "true_pairs": tp,
        "pair_precision": tp / positives if positives else None,
        "pair_recall": tp / actual if actual else None,
    }


def landmark_scores(
    reference: Array, estimate: Array, gate_m: float
) -> dict[str, float | int | None]:
    """Max-cardinality gated 1:1 matches then minimum distance in a common metric frame."""
    if (
        not np.isfinite(gate_m)
        or gate_m <= 0
        or any(
            x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all()
            for x in (reference, estimate)
        )
    ):
        raise ValueError("Invalid positions or gate")
    distances = cdist(reference, estimate)
    rows, cols = linear_sum_assignment(
        np.where(distances <= gate_m, distances / gate_m, min(distances.shape) + 1)
    )
    errors = distances[rows, cols]
    errors = errors[errors <= gate_m]
    return {
        "matches": len(errors),
        "missed": len(reference) - len(errors),
        "spurious": len(estimate) - len(errors),
        "rmse_m": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
    }
