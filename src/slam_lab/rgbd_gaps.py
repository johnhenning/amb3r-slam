"""Deterministic depth outages and time coverage of observed RGB-D poses."""

import numpy as np

from .contracts import Array, JsonObject


def depth_outages(count: int, width: int, period: int) -> Array:
    """Blank the first width depth frames in each period of associated pairs."""
    if count < 1 or not 0 <= width < period:
        raise ValueError("Require paired frames and 0 <= drop depth < period")
    return np.arange(count) % period < width


def pose_gaps(times: Array, present: Array) -> JsonObject:
    """Summarize missing samples including both ends of the original stream."""
    if (
        times.ndim != 1
        or times.shape != present.shape
        or present.dtype != bool
        or not len(times)
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
    ):
        raise ValueError("Expected increasing timestamps and matching boolean mask")
    ids = np.flatnonzero(present)
    boundaries = np.r_[-1, ids, len(times)]
    hits = times[ids]
    return {
        "frames": len(times),
        "poses": len(ids),
        "fraction": len(ids) / len(times),
        "leading_missing": int(boundaries[1]),
        "trailing_missing": int(len(times) - 1 - boundaries[-2]),
        "longest_missing": int(np.diff(boundaries).max() - 1),
        "leading_s": float(hits[0] - times[0]) if len(ids) else None,
        "trailing_s": float(times[-1] - hits[-1]) if len(ids) else None,
        "max_interpose_s": float(np.diff(hits).max()) if len(ids) > 1 else None,
        "source_span_s": float(times[-1] - times[0]),
    }
