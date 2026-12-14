"""One calibrated replay per fresh process. Observations never contain reference poses."""

import hashlib
import json
import platform
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from .benchmark import sha256_file
from .contracts import Array, JsonObject
from .diagnostics.profiling import ReplayProfiler
from .evaluation import evaluate, write_tum
from .sensors import Kind, Packet, Rig, SensorApproach, replay


def run_sensors(
    output: Path,
    rig: Rig,
    streams: Mapping[str, Iterable[Packet]],
    factory: Callable[[Path, Rig], SensorApproach],
    reference: Callable[[], tuple[Array, Array]],
    *,
    anchor: str,
    supported: set[Kind],
    required: set[Kind],
    sequence: str,
    approach: str,
    revision: str,
    config: JsonObject,
    environment: JsonObject,
    alignment: str = "se3",
) -> JsonObject:
    """Evaluate world-from-anchor poses. Setup and reference evaluation are outside replay."""
    if anchor not in rig or alignment not in ("se3", "sim3") or not revision.strip():
        raise ValueError("Invalid anchor, alignment or revision")
    output.mkdir(parents=True, exist_ok=False)
    calibration = {k: asdict(c) for k, c in rig.items()}
    (output / "rig.json").write_text(
        json.dumps(calibration, sort_keys=True, default=lambda x: x.tolist(), allow_nan=False)
    )
    (output / "environment.json").write_text(
        json.dumps(
            {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                **environment,
            },
            indent=2,
            allow_nan=False,
        )
    )
    frozen = json.loads(json.dumps(config, allow_nan=False))
    stamps: list[float] = []
    latency: list[float] = []
    counts = dict.fromkeys(rig, 0)
    manifest = hashlib.sha256((output / "rig.json").read_bytes())
    start = time.perf_counter()
    method = factory(output / "runtime", rig)
    setup = time.perf_counter() - start
    try:
        mode = getattr(method, "execution_mode", "in-process")
        offline = mode == "offline-subprocess"
        if getattr(method, "revision", revision) != revision:
            raise ValueError("Adapter revision mismatch")
        with ReplayProfiler(output / "profile", tree=offline):
            start = time.perf_counter()
            for packet in replay(rig, streams, supported, required):
                counts[packet.sensor] += 1
                manifest.update(json.dumps([packet.sensor, packet.stamp_ns]).encode())
                for field in fields(packet.value):
                    value = getattr(packet.value, field.name)
                    if value is None:
                        continue
                    a = np.ascontiguousarray(value)
                    manifest.update(str((field.name, a.shape, a.dtype.str)).encode())
                    manifest.update(a.data)
                tick = time.perf_counter()
                method.push(packet)
                if packet.sensor == anchor:
                    latency.append((time.perf_counter() - tick) * 1e3)
                    stamps.append(packet.time_ns(rig) / 1e9)
            drain = time.perf_counter()
            trajectory = method.finish()
            finish = time.perf_counter() - drain
            elapsed = time.perf_counter() - start
    except BaseException as error:
        try:
            method.close()
        except BaseException as cleanup:
            error.add_note(f"Adapter cleanup also failed: {cleanup!r}")
        raise
    else:
        method.close()
    times = np.asarray(stamps)
    if np.any(np.diff(times) <= 0):
        raise ValueError("Anchor time precision lost converting ns to seconds")
    trajectory.validate(times)
    write_tum(output / "trajectory.tum", trajectory.timestamps, trajectory.poses)
    write_tum(output / "reference.tum", *reference())
    metrics = {"final": evaluate(output / "reference.tum", output / "trajectory.tum", alignment)}
    online = getattr(method, "online", None)
    if online is not None:
        online.validate(times)
        write_tum(output / "trajectory_online.tum", online.timestamps, online.poses)
        metrics["online"] = evaluate(
            output / "reference.tum", output / "trajectory_online.tum", alignment
        )
    np.savetxt(
        output / "latency.csv",
        np.column_stack([np.arange(len(times)), times, latency]),
        delimiter=",",
        header="frame,timestamp,push_latency_ms",
        comments="",
    )
    present = np.isin(times, trajectory.timestamps)
    result: JsonObject = {
        "schema_version": 2,
        "sequence": sequence,
        "approach": approach,
        "approach_revision": revision,
        "protocol": f"calibrated-{alignment}-v1",
        "anchor": anchor,
        "sensor_counts": counts,
        "sensor_kinds": {k: v.kind for k, v in rig.items()},
        "input_manifest_sha256": manifest.hexdigest(),
        "groundtruth_sha256": sha256_file(output / "reference.tum"),
        "sampled_frames": len(times),
        "sampling_stride": frozen.get("sampling_stride", 1),
        "max_frames": frozen.get("max_frames"),
        "estimate_fraction": float(present.mean()),
        "sampled_gt_match_fraction": metrics["final"]["matched_poses"] / len(times),
        "metrics": metrics,
        "config": frozen,
        "latency_kind": "spooling" if offline else "push",
        "measurement_scope": "Decode, validate, hash and push all packets, then finish"
        + (" including process startup and model loading" if offline else ""),
        "statistics": {
            "execution_mode": mode,
            "replay_elapsed_s": elapsed,
            "factory_setup_s": setup,
            "finish_s": finish,
            "end_to_end_fps": len(times) / elapsed,
            "missing_poses": int((~present).sum()),
            "resumed_estimates": int(
                np.count_nonzero(~present[:-1] & present[1:] & np.maximum.accumulate(present)[:-1])
            ),
            "push_latency_ms": {f"p{q}": float(np.percentile(latency, q)) for q in (50, 95, 99)},
            "diagnostics": getattr(method, "diagnostics", {}),
        },
    }
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
