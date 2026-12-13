from pathlib import Path

import pytest

from amber_slam.profiling import ReplayProfiler


def test_profile_records_stages_and_memory(tmp_path: Path) -> None:
    profile = ReplayProfiler(tmp_path, interval_s=0.01)
    with profile:
        result = profile.wrap("sum", sum)(range(10000))
    assert result == 49995000
    assert profile.summary["elapsed_s"] > 0
    assert profile.summary["rss_peak_bytes_sampled"] > 0
    assert profile.summary["stages"]["sum"]["calls"] == 1
    assert (tmp_path / "stages.json").is_file()
    assert (tmp_path / "samples.csv").is_file()
    assert not profile.thread.is_alive()


def test_profile_preserves_exception_and_joins(tmp_path: Path) -> None:
    profile = ReplayProfiler(tmp_path)
    with pytest.raises(ValueError, match="application"):
        with profile:
            raise ValueError("application")
    assert not profile.thread.is_alive()
    assert not (tmp_path / "summary.json").exists()


def test_waited_cpu_and_sampled_descendants(tmp_path: Path) -> None:
    import subprocess
    import sys

    profile = ReplayProfiler(tmp_path, interval_s=0.01, tree=True)
    with profile:
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import time; x=bytearray(8000000); sum(range(1000000)); time.sleep(0.3)",
            ],
            check=True,
        )
    assert 0 < profile.summary["child_cpu_s"] <= profile.summary["cpu_total_s"]
    assert profile.summary["descendants_peak_sampled"] >= 1
    assert profile.summary["rss_peak_bytes_sampled"] > profile.samples[0]["rss_bytes"]
    assert profile.samples[-1]["descendants"] == 0
