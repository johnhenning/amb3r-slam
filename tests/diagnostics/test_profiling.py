from pathlib import Path

import pytest

from slam_lab.diagnostics.profiling import ReplayProfiler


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
    import csv
    import json
    import subprocess
    import sys

    # Test in the documented fresh parent. A pytest worker can already have
    # long-lived descendants from offline tracking or other integration tests.
    code = """
import subprocess
import sys
from pathlib import Path
from slam_lab.diagnostics.profiling import ReplayProfiler
with ReplayProfiler(Path(sys.argv[1]), interval_s=.01, tree=True):
    subprocess.run([sys.executable, "-c",
        "import time; x=bytearray(8000000); sum(range(1000000)); time.sleep(0.3)"], check=True)
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)
    summary = json.loads((tmp_path / "summary.json").read_text())
    with (tmp_path / "samples.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    assert 0 < summary["child_cpu_s"] <= summary["cpu_total_s"]
    assert summary["descendants_peak_sampled"] >= 1
    assert summary["rss_peak_bytes_sampled"] > int(samples[0]["rss_bytes"])
    assert int(samples[-1]["descendants"]) == 0


def test_unavailable_process_counters_are_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psutil

    for method in ("io_counters", "cpu_affinity"):
        monkeypatch.delattr(psutil.Process, method, raising=False)
    with ReplayProfiler(tmp_path) as profile:
        pass
    assert profile.summary["rss_peak_bytes_sampled"] > 0
    for key in (
        "storage_read_bytes",
        "storage_write_bytes",
        "read_syscalls",
        "write_syscalls",
        "cpu_affinity_count",
    ):
        assert key not in profile.summary
