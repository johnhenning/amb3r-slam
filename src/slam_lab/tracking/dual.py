"""Paced local odometry with an independent, bounded learned mapping service."""

from __future__ import annotations

import json
import math
import mmap
import socket
import struct
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..backend import HierarchicalBackend, SlamConfig
from ..benchmark import _TimedModel, deadline_metrics, plot_sequence, sha256_file, tum_rgb_samples
from ..contracts import Array, BenchmarkResult, RunStatistics
from ..diagnostics.gpu import Sampler
from ..diagnostics.profiling import ReplayProfiler
from ..evaluation import evaluate, read_tum, write_tum
from ..mapping.resident import ResidentBackend
from ..runtime import SlamSystem
from ..types import Frame, GeometryModel

Mapper = Callable[[GeometryModel, Path, SlamConfig], HierarchicalBackend]
Geometry = Callable[[int, Array], tuple[Array, Array]]
Samples = Sequence[tuple[float, Path]]


@dataclass(frozen=True)
class DualPlan:
    engine: Path
    policy: str = "adaptive"
    interval: int = 16
    minimum: int = 5
    cpu: int = -1
    mapper: Mapper = ResidentBackend
    on_pose: Callable[[int, float, Array | None], None] | None = None

    def __post_init__(self) -> None:
        if self.policy not in {"fixed", "adaptive", "bootstrap"} or self.cpu < -1:
            raise ValueError("Invalid refresh policy or CPU")
        if self.interval < 2 or not 1 <= self.minimum <= self.interval:
            raise ValueError("Invalid refresh bounds")


def _receive(stream: socket.socket, samples: Samples, plan: DualPlan) -> tuple[Array, Array]:
    # Consume each fixed record as soon as it arrives. Keep draining the
    # native stream after a subscriber error, then propagate that error.
    packets = np.empty((len(samples), 18))
    arrivals = np.empty(len(samples), dtype=np.int64)
    failure = None
    with stream.makefile("rb") as reader:
        for i, (stamp, _) in enumerate(samples):
            payload = reader.read(18 * 8)
            arrivals[i] = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            if len(payload) != 18 * 8:
                raise RuntimeError("Incomplete pose stream")
            row = np.frombuffer(payload, dtype="=f8")
            if row[0] != i or row[1] not in (0, 1) or not np.isfinite(row).all():
                raise RuntimeError("Invalid pose stream")
            packets[i] = row
            if plan.on_pose is not None and failure is None:
                try:
                    plan.on_pose(i, stamp, row[2:].reshape(4, 4).copy() if row[1] else None)
                except Exception as error:
                    failure = error
        if reader.read(1):
            raise RuntimeError("Surplus pose stream")
    if failure is not None:
        raise failure
    return packets, arrivals


def _serve(memory: mmap.mmap, channel: socket.socket, geometry: Geometry, count: int) -> list[int]:
    keys: list[int] = []
    while True:
        message = channel.recv(1)
        if message == b"E":
            return keys
        if message != b"K":
            raise RuntimeError("Native tracker stopped without completion")
        index, rows, cols = struct.unpack_from("=iii", memory)
        if not (
            0 <= index < count
            and rows > 0
            and cols > 0
            and rows * cols * 3 + 16 <= len(memory)
            and (index > keys[-1] if keys else index == 0)
        ):
            raise ValueError("Invalid keyframe")
        rgb = np.frombuffer(memory, np.uint8, rows * cols * 3, 16).reshape(rows, cols, 3).copy()
        depth, k = geometry(index, rgb)
        values = np.ascontiguousarray(depth, dtype="=f4")
        if (
            values.ndim != 2
            or not values.size
            or 48 + values.nbytes > len(memory)
            or k.shape != (3, 3)
        ):
            raise ValueError("Invalid geometry size")
        struct.pack_into(
            "=iii4x4d", memory, 0, index, *values.shape, k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        )
        memory[48 : 48 + values.nbytes] = values.tobytes()
        keys.append(index)
        channel.sendall(b"D")


def replay(
    plan: DualPlan, samples: Samples, output: Path, geometry: Geometry
) -> tuple[Array, Array, Array]:
    """Return publication records, requested key indices and native timing rows."""
    trace = output / "native.csv"
    offsets = [math.ceil((t - samples[0][0]) * 1e9) for t, _ in samples]
    if not samples or any("\n" in str(path) or "\r" in str(path) for _, path in samples):
        raise ValueError("Invalid input manifest")
    control, worker = socket.socketpair()
    poses, publisher = socket.socketpair()
    with (
        control,
        worker,
        poses,
        publisher,
        tempfile.TemporaryDirectory() as root,
        tempfile.TemporaryFile() as slot,
    ):
        slot.truncate(4 * 1024 * 1024)
        manifest = Path(root) / "samples.tsv"
        manifest.write_text(
            "".join(
                f"{ns}\t{path.resolve()}\n" for ns, (_, path) in zip(offsets, samples, strict=True)
            )
        )
        fds = slot.fileno(), worker.fileno(), publisher.fileno()
        args = [
            str(plan.engine.resolve()),
            str(manifest),
            str(trace),
            *map(str, fds),
            str(plan.interval),
            str(plan.minimum),
            str(plan.cpu),
            plan.policy,
        ]
        with (
            mmap.mmap(slot.fileno(), 0) as memory,
            ThreadPoolExecutor(1) as executor,
            subprocess.Popen(args, pass_fds=fds) as child,
        ):
            publisher.close()
            worker.close()
            try:
                receiver = executor.submit(_receive, poses, samples, plan)
                keys = _serve(memory, control, geometry, len(samples))
                if child.wait(timeout=5):
                    raise RuntimeError("Native worker failed")
                packets, arrivals = receiver.result(timeout=5)
            finally:
                if child.poll() is None:
                    child.kill()
    rows = np.genfromtxt(trace, delimiter=",", names=True, dtype=None, encoding="utf8", ndmin=1)
    if (
        not np.array_equal(rows["index"], packets[:, 0])
        or not np.array_equal(rows["valid"], packets[:, 1])
        or not np.array_equal(rows["release_ns"], offsets)
        or not np.array_equal(np.flatnonzero(rows["submitted"]), keys)
        or not keys
        or np.any(packets[keys, 1] == 0)
        or np.any(rows["start_ns"] < rows["release_ns"])
        or np.any(rows["decoded_ns"] < rows["start_ns"])
        or np.any(rows["ready_ns"] < rows["decoded_ns"])
    ):
        raise RuntimeError("Invalid native trace")
    # Clock sample precedes publication by one clock read, making this
    # a conservative estimate of cross-process delivery latency.
    transfer = arrivals - rows["monotonic_ns"]
    if (transfer < 0).any():
        raise RuntimeError("Invalid IPC clock")
    delivered = rows["publication_ns"] + transfer
    np.savetxt(
        output / "subscriber.csv",
        np.column_stack([rows["index"], transfer, delivered]),
        fmt="%d",
        header="index,transfer_ns,delivered_ns",
        comments="",
        delimiter=",",
    )
    return packets, np.asarray(keys), rows


def correct(poses: Array, times: Array, keys: Array, mapped: Array) -> Array:
    """Interpolate map-from-odometry at measurement times, freezing the tail."""
    changes = mapped @ np.linalg.inv(poses[keys])
    if len(keys) == 1:
        return changes[0] @ poses
    corrections = np.repeat(np.eye(4)[None], len(times), axis=0)
    knots = times[keys]
    corrections[:, :3, :3] = Slerp(knots, Rotation.from_matrix(changes[:, :3, :3]))(
        np.minimum(times, knots[-1])
    ).as_matrix()
    for axis in range(3):
        corrections[:, axis, 3] = np.interp(times, knots, changes[:, axis, 3])
    return corrections @ poses


def score(rows: Array, output: Path, stats: RunStatistics) -> None:
    release, start, ready = (
        rows[key].astype(float) / 1e9 for key in ("release_ns", "start_ns", "ready_ns")
    )
    np.savetxt(
        output / "release.csv",
        np.column_stack([release, start, ready]),
        delimiter=",",
        header="release_s,callback_start_s,online_ready_s",
        comments="",
    )
    stats.update(**deadline_metrics(release, ready, output / "deadlines.csv"))
    lost = rows["valid"] == 0
    late = (rows["ready_ns"] - rows["release_ns"]) * 30 >= 1_000_000_000
    misses = lost | late
    stats.update(
        lost_frames=int(lost.sum()),
        late_30hz=int(late.sum()),
        missed_30hz=int(misses.sum()),
        tracking_coverage=float(np.mean(~lost)),
        cold_ms=float(ready[0] * 1000),
        warm_missed_30hz=int(misses[1:].sum()),
        warm_p99_ms=float(np.percentile((ready - release)[1:] * 1000, 99)),
    )
    if (output / "subscriber.csv").is_file():
        delivered = np.loadtxt(
            output / "subscriber.csv", skiprows=1, delimiter=",", dtype=np.int64
        )[:, 2]
        delays = delivered - rows["release_ns"]
        stats.update(
            subscriber_missed_30hz=int(np.count_nonzero((delays * 30 >= 1_000_000_000) | lost)),
            subscriber_p99_ms=float(np.percentile(delays, 99) * 1e-6),
        )
    next_misses = (ready[:-1] >= release[1:]) | lost[:-1]
    stats.update(
        missed_deadlines=int(next_misses.sum()), deadline_miss_fraction=float(next_misses.mean())
    )


def run_dual_sequence(
    directory: Path,
    output: Path,
    frontend: GeometryModel,
    backend: GeometryModel,
    config: SlamConfig,
    *,
    plan: DualPlan,
    stride: int = 1,
    max_frames: int | None = None,
    gpu: Sampler | None = None,
    asynchronous: bool = True,
    max_pending_windows: int = 2,
) -> BenchmarkResult:
    samples, total = tum_rgb_samples(directory, stride, max_frames)
    output.mkdir(parents=True)
    times = np.array([t for t, _ in samples])
    write_tum(output / "reference.tum", *read_tum(directory / "groundtruth.txt"))
    inputs = [(t, p.relative_to(directory).as_posix(), sha256_file(p)) for t, p in samples]
    (output / "inputs.json").write_text(json.dumps(inputs, indent=2))
    with ReplayProfiler(output / "profile", tree=gpu is not None, gpu=gpu) as profile:
        start = time.perf_counter()
        with SlamSystem(
            _TimedModel(profile, "frontend.inference", frontend),
            _TimedModel(profile, "backend.inference", backend),
            output / "runtime",
            config,
            asynchronous,
            max_pending_windows,
            backend_factory=plan.mapper,
        ) as core:
            core.store.compress = False
            core.frontend.capture_geometry = True
            core.backend.prepare = profile.wrap("mapping.prepare", core.backend.prepare)
            core.backend.integrate = profile.wrap("graph.integrate", core.backend.integrate)
            core.backend.graph.optimize = profile.wrap(
                "graph.optimize", core.backend.graph.optimize
            )

            def refresh(index: int, rgb: Array) -> tuple[Array, Array]:
                core.push(Frame(core.count, samples[index][0], rgb))
                return core.frontend.last_geometry

            packets, keys, rows = replay(plan, samples, output, profile.wrap("tracking", refresh))
            drained = time.perf_counter()
        end = time.perf_counter()
    elapsed = end - start
    valid = packets[:, 1].astype(bool)
    online = packets[:, 2:].reshape(-1, 4, 4)
    mapped = core.trajectory()
    corrected = correct(online, times, keys, mapped)
    write_tum(output / "keys.tum", times[keys], mapped)
    latency = (rows["ready_ns"] - rows["start_ns"]) * 1e-6
    np.savetxt(
        output / "latency.csv",
        np.column_stack([np.arange(len(times)), times, latency]),
        delimiter=",",
        header="frame,timestamp,push_latency_ms",
        comments="",
    )
    stats = core.statistics()
    stats.update(
        frames=len(times),
        keyframes=len(keys),
        keyframe_interval=plan.interval,
        release_scheduler="native-process",
        replay_elapsed_s=elapsed,
        end_to_end_fps=len(times) / elapsed,
        realtime_factor=float(times[-1] - times[0]) / elapsed,
        final_drain_s=end - drained,
        push_latency_ms_p50=float(np.median(latency)),
        push_latency_ms_p95=float(np.percentile(latency, 95)),
        push_latency_ms_p99=float(np.percentile(latency, 99)),
        push_throughput_fps=1000 / float(np.mean(latency)),
    )
    score(rows, output, stats)
    energy = profile.summary.get("gpu", {}).get("energy_j")
    if energy is not None:
        stats["device_energy_j_per_frame"] = energy / len(times)
    (output / "timing.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    metrics = {}
    for label, filename, poses in [
        ("online", "trajectory_online.tum", online),
        ("corrected", "trajectory.tum", corrected),
    ]:
        write_tum(output / filename, times[valid], poses[valid])
        for mode in ("sim3", "se3"):
            metrics[label if mode == "sim3" else label + "_se3"] = evaluate(
                output / "reference.tum", output / filename, mode
            )
    result: BenchmarkResult = {
        "pipeline": {
            "tracking": "native-local",
            "release": "process",
            "ingress": "opencv",
            "mapping": plan.mapper.__name__,
            "refresh": plan.policy,
        },
        "sequence": directory.name,
        "source_rgb_frames": total,
        "sampled_frames": len(times),
        "sampling_stride": stride,
        "max_frames": max_frames,
        "sampled_duration_s": float(times[-1] - times[0]),
        "sampled_gt_match_fraction": metrics["corrected"]["matched_poses"] / len(times),
        "groundtruth_sha256": sha256_file(directory / "groundtruth.txt"),
        "rgb_list_sha256": sha256_file(directory / "rgb.txt"),
        "input_manifest_sha256": sha256_file(output / "inputs.json"),
        "config": {
            **asdict(config),
            "minimum_interval": plan.minimum,
            "tracking_cpu": plan.cpu,
            "engine_sha256": sha256_file(plan.engine),
        },
        "statistics": stats,
        "metrics": metrics,
        "measurement_scope": "Source-paced native publication including cold start, mapping and drain in replay time",
    }
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    plot_sequence(output, directory.name)
    return result
