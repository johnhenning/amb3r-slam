import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from slam_lab.contracts import Array
from slam_lab.streams.ingress import pipe_rgb


def _replay(offsets: Sequence[int], decode: Callable[[int], None]) -> int:
    for i in range(len(offsets)):
        decode(i)
    return len(offsets)


def test_offsets() -> None:
    with pytest.raises(ValueError, match="Offsets"):
        pipe_rgb([], [0], _replay, lambda *_: None, time.perf_counter())


def test_rust_transfer(tmp_path: Path) -> None:
    pytest.importorskip("robotics_transport")
    paths = []
    for i in range(12):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (9 + i, 7), (i, 127, 30)).save(path)
        paths.append(path)
    seen = []

    def check(i: int, rgb: Array) -> None:
        if i == 0:
            time.sleep(0.02)
        assert rgb.shape == (7, 9 + i, 3) and rgb.dtype == np.uint8
        assert (rgb == [i, 127, 30]).all()
        seen.append(i)

    n, stats = pipe_rgb(paths, list(range(12)), _replay, check, time.perf_counter())
    assert n == 12 and seen == list(range(12))
    assert stats["peak"] <= 2
    assert stats["accepted"] == stats["delivered"] == 12
    assert stats["closed"] and not stats["expired"] and not stats["gaps"]

    def reject(index: int, rgb: Array) -> None:
        time.sleep(0.02)
        raise ValueError("consumer failed")

    with pytest.raises(ValueError, match="consumer failed"):
        pipe_rgb(paths, list(range(12)), _replay, reject, time.perf_counter())
    with pytest.raises(FileNotFoundError):
        pipe_rgb(
            [paths[0], tmp_path / "bad.png"], [0, 1], _replay, lambda *_: None, time.perf_counter()
        )
