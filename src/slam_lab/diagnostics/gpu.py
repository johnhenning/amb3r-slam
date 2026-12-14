"""Optional device-wide NVML telemetry. No driver imports during CPU replay."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib import import_module

from ..contracts import JsonObject

Sampler = Callable[[], JsonObject]


@contextmanager
def cuda_monitor() -> Iterator[tuple[JsonObject, Sampler]]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    nv = import_module("pynvml")
    nv.nvmlInit()
    try:
        uuid = "GPU-" + str(props.uuid).removeprefix("GPU-")
        handle = nv.nvmlDeviceGetHandleByUUID(uuid)
        hardware = {
            "model": props.name,
            "vram_bytes": props.total_memory,
            "cuda": torch.version.cuda,
            "driver": nv.nvmlSystemGetDriverVersion(),
            "compute_capability": [props.major, props.minor],
        }

        def sample() -> JsonObject:
            power = None
            try:
                power = nv.nvmlDeviceGetPowerUsage(handle) / 1000
            except nv.NVMLError_NotSupported:
                pass
            return {
                "gpu_power_w": power,
                "gpu_used_mib": nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20,
                "gpu_utilization_pct": nv.nvmlDeviceGetUtilizationRates(handle).gpu,
            }

        yield hardware, sample
    finally:
        nv.nvmlShutdown()


def device_summary(samples: list[JsonObject]) -> JsonObject:
    """Trapezoidal estimate over observed times only, with no gap imputation."""
    summary: JsonObject = {
        "scope": "Whole device, including unrelated processes",
        "peak_used_mib_sampled": max(s["gpu_used_mib"] for s in samples),
    }
    if len(samples) < 2:
        return summary
    duration = samples[-1]["elapsed_s"] - samples[0]["elapsed_s"]
    if duration <= 0:
        return summary
    summary["observation_s"] = duration
    for key, field, divisor in [
        ("gpu_power_w", "energy_j", 1),
        ("gpu_utilization_pct", "mean_utilization_pct", duration),
    ]:
        if all(s[key] is not None for s in samples):
            summary[field] = (
                sum(
                    (b["elapsed_s"] - a["elapsed_s"]) * (a[key] + b[key]) / 2
                    for a, b in zip(samples, samples[1:])
                )
                / divisor
            )
    return summary
