"""Optional paced RGB ingress. The caller retains ownership of SLAM."""

import struct
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from threading import Condition
from typing import TypeVar

import numpy as np
from PIL import Image

from ..contracts import Array

_T = TypeVar("_T")
_SIZE = struct.Struct("<II")


def pipe_rgb(
    paths: Sequence[Path],
    offsets_ns: Sequence[int],
    replay: Callable[[Sequence[int], Callable[[int], None]], _T],
    consume: Callable[[int, Array], None],
    origin: float,
) -> tuple[_T, dict[str, int]]:
    """Decode released images in one producer, backpressure at two queued frames.

    The sole clock is nanoseconds from the benchmark epoch. No expiration
    during a trial. The caller must account for the full delay from release.
    """
    if len(paths) != len(offsets_ns):
        raise ValueError("Offsets and paths differ")
    channel = import_module("robotics_transport").Mailbox("fifo", 2, 64 * 1024**2, 2**64 - 1)
    wake = Condition()
    cancelled = False

    def now() -> int:
        return int((time.perf_counter() - origin) * 1e9)

    def decode(index: int) -> None:
        with Image.open(paths[index]) as im:
            payload = _SIZE.pack(im.height, im.width) + im.convert("RGB").tobytes()
        with wake:
            while not cancelled:
                if channel.send(index, offsets_ns[index], now(), payload):
                    wake.notify_all()
                    return
                wake.wait()
            raise RuntimeError("RGB consumer stopped")

    def produce() -> _T:
        try:
            return replay(offsets_ns, decode)
        finally:
            with wake:
                channel.close()
                wake.notify_all()

    with ThreadPoolExecutor(1, thread_name_prefix="rgb") as pool:
        future = pool.submit(produce)
        try:
            for index in range(len(paths)):
                with wake:
                    while (message := channel.receive(now())) is None:
                        if channel.stats()["closed"]:
                            # Re-raise any producer failure before diagnosing a short stream.
                            future.result()
                            raise RuntimeError("Missing decoded frame")
                        wake.wait()
                    wake.notify_all()
                seq, acquired, _, payload = message
                if seq != index or acquired != offsets_ns[index]:
                    raise RuntimeError("Reordered RGB stream")
                h, w = _SIZE.unpack_from(payload)
                rgb = np.frombuffer(payload, np.uint8, offset=_SIZE.size).reshape(h, w, 3)
                consume(index, rgb)
            events = future.result()
            return events, channel.stats()
        finally:
            with wake:
                cancelled = True
                wake.notify_all()
