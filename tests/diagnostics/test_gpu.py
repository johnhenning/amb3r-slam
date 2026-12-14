from pathlib import Path

from slam_lab.diagnostics.experiment_tracking import resource_history
from slam_lab.diagnostics.gpu import device_summary
from slam_lab.diagnostics.profiling import ReplayProfiler


def test_energy_uses_actual_intervals_and_missing_power() -> None:
    samples = [
        dict(elapsed_s=t, gpu_utilization_pct=u, gpu_used_mib=u, gpu_power_w=u)
        for t, u in [(0, 0), (1, 20), (4, 60)]
    ]
    result = device_summary(samples)
    assert result["energy_j"] == 130
    assert result["mean_utilization_pct"] == 32.5
    assert result["peak_used_mib_sampled"] == 60
    assert "energy_j" not in device_summary([samples[0], dict(samples[1], gpu_power_w=None)])


def test_device_history(tmp_path: Path) -> None:
    with ReplayProfiler(
        tmp_path,
        tree=True,
        gpu=lambda: dict(gpu_power_w=None, gpu_utilization_pct=0, gpu_used_mib=32),
    ) as profile:
        pass
    assert profile.summary["gpu_memory_measured"]
    row = next(resource_history(tmp_path / "samples.csv"))
    assert row["resources/gpu_utilization_pct"] == 0
    assert row["resources/gpu_used_mib"] == 32
    assert "resources/gpu_power_w" not in row
