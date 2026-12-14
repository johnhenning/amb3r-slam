import subprocess
import sys
from pathlib import Path

import pytest

from slam_lab import remote


def test_pins_and_transport() -> None:
    assert remote.transport(None, "demo") == ["colab", "ssh", "-s", "demo", "--"]
    assert remote.transport("lab", "demo")[-1] == "lab"
    with pytest.raises(ValueError):
        remote.worker("main", 8, "xyz")
    script = remote.worker("a" * 40, 8, "freiburg1_xyz")
    assert "--max-frames 8" in script and remote.MODEL in script
    assert "--max-frames" not in remote.worker("a" * 40, None, "xyz")
    subprocess.run(["bash", "-n", "-c", remote.launch("trial", script, 60)], check=True)


def test_disconnect_after_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(remote.time, "sleep", lambda _: None)
    wrapper = tmp_path / "connection"
    wrapper.write_text("""bash -c "$1" || exit 2
if mkdir dropped 2>/dev/null; then exit 255; fi
""")
    script = """echo invoked >> ../../invocations
mkdir -p artifacts/replay/xyz/runtime
echo '{}' > artifacts/replay/xyz/results.json
echo 'large' > artifacts/replay/xyz/runtime/cache
"""
    target = tmp_path / "retrieved"
    assert remote.execute(["bash", str(wrapper)], "a" * 16, script, target, 10) == 0
    assert (tmp_path / "invocations").read_text() == "invoked\n"
    assert (target / "artifacts/replay/xyz/results.json").is_file()
    assert not (target / "artifacts/replay/xyz/runtime").exists()


def test_failure_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert (
        remote.execute(["bash", "-c"], "b" * 16, "echo fail; exit 7", tmp_path / "failed", 10) == 7
    )
    assert (tmp_path / "failed/artifacts/trial.log").read_text().strip() == "fail"


def test_resume_and_teardown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(remote.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))

    def trial(ssh: list[str], token: str, script: str, target: Path, seconds: int) -> int:
        target.mkdir()
        (target / "done").write_text("0")
        return 0

    monkeypatch.setattr(remote, "execute", trial)
    argv = ["remote", "--output", str(tmp_path / "group"), "--commit", "a" * 40]
    monkeypatch.setattr(sys, "argv", argv)
    remote.main()
    remote.main()
    assert [c[1] for c in calls] == ["new", "stop"]
    assert calls[0][-1] == "L4" and calls[0][3] == calls[1][3]
    monkeypatch.setattr(sys, "argv", argv + ["--gpu", "A100"])
    with pytest.raises(SystemExit):
        remote.main()
    monkeypatch.setattr(sys, "argv", argv + ["--frames", "12"])
    with pytest.raises(SystemExit):
        remote.main()
    assert len(calls) == 2


def test_recover_before_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    root = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["remote", "--commit", "a" * 40, "--output", str(root)])
    monkeypatch.setattr(remote.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))

    def disconnect(*args: object) -> int:
        raise TimeoutError

    monkeypatch.setattr(remote, "execute", disconnect)
    with pytest.raises(TimeoutError):
        remote.main()
    assert [c[1] for c in calls] == ["new"]

    def retrieve(ssh: list[str], directory: str, target: Path) -> int:
        assert ssh[3] == calls[0][3]
        target.mkdir()
        (target / "done").write_text("0")
        return 0

    monkeypatch.setattr(remote, "transfer", retrieve)
    sys.argv.append("--recover")
    remote.main()
    assert [c[1] for c in calls] == ["new", "stop"]
    assert (root / "trial-001/done").is_file()


def test_adc_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(remote.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    monkeypatch.setattr(
        sys, "argv", ["remote", "--adc", "--output", str(tmp_path / "adc"), "--commit", "b" * 40]
    )

    def trial(ssh: list[str], token: str, script: str, target: Path, seconds: int) -> int:
        calls.append(ssh)
        target.mkdir()
        return 0

    monkeypatch.setattr(remote, "execute", trial)
    remote.main()
    assert [c[:3] for c in calls] == [
        ["colab", "--auth=adc", cmd] for cmd in ("new", "ssh", "stop")
    ]
    assert len({c[4] for c in calls}) == 1
    assert remote.transport("lab", "demo", True) == remote.transport("lab", "demo")


def test_remote_timing_options_are_explicit() -> None:
    default = remote.worker("c" * 40, 80, "freiburg1_xyz")
    timing = remote.worker("c" * 40, 80, "freiburg1_xyz", stride=1, paced=True, batched_graph=True)
    assert (
        default.replace("--max-frames 80", "--max-frames 80 --stride 1 --paced --batched-graph")
        == timing
    )
    with pytest.raises(ValueError, match="stride"):
        remote.worker("c" * 40, 80, "freiburg1_xyz", stride=0)


def test_hybrid_provisioning() -> None:
    import subprocess

    for install in (True, False):
        cmd = remote.worker(
            "d" * 40,
            None,
            "freiburg1_xyz",
            stride=1,
            hybrid_interval=12,
            overlap_keys=True,
            trt_mlp=True,
            install_opencv=install,
        )
        subprocess.run(["bash", "-n"], input=cmd, text=True, check=True)
        assert ("apt-get" in cmd) == install
        assert cmd.index("sh native/build.sh") < cmd.index("SLAM_TRACKER=")
        assert cmd.index("SLAM_TRT=") < cmd.index("scripts/benchmark_tum.py")
        assert "--native-tracker track.so --keyframe-interval 12 --overlap-keys --trt-mlp" in cmd
    with pytest.raises(ValueError, match="hybrid interval"):
        remote.worker("d" * 40, 8, "freiburg1_xyz", overlap_keys=True)


def test_vggt_uses_pinned_separate_environment() -> None:
    script = remote.worker("d" * 40, None, "freiburg1_xyz", stride=1, vggt="defaults")
    assert "freiburg1_xyz defaults --stride 1" in script
    assert "benchmark_tum.py" not in script
    assert "freiburg1_xyz smoke --max-frames 5" in remote.worker(
        "d" * 40, 5, "freiburg1_xyz", vggt="smoke"
    )
    subprocess.run(["bash", "-n", "scripts/vggt_cuda.sh"], check=True)
    with pytest.raises(ValueError, match="VGGT"):
        remote.worker("d" * 40, 8, "freiburg1_xyz", vggt="defaults", paced=True)


def test_campaign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    group = remote.Campaign(
        (
            remote.Replay("smoke", "native-flow", 40),
            remote.Replay("replay", "native-overlap"),
            remote.Replay("flow2", "native-flow"),
        ),
        lambda: "echo preparing",
    )
    script = remote.worker(
        "e" * 40, None, "freiburg1_xyz", campaign=group, hybrid_interval=16, stride=1
    )
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert 'export PYTHONPATH="$PWD/src"' in script
    assert "uv sync --locked --group da3 --extra gpu" in script
    assert script.count("uv.lock") == 1
    assert 'sha256sum uv.lock > "$out/lock.sha256"' in script
    assert ".venv/bin/python -u scripts/benchmark_tum.py" in script
    assert script.count("uv sync") == 1 and script.count("--pipeline") == 3
    assert script.count("--max-frames") == 1 and '--max-frames 40 --output "$out/smoke"' in script
    assert (
        script.index("echo preparing")
        < script.index("Starting smoke")
        < script.index("Starting replay")
        < script.index("Starting flow2")
    )
    with pytest.raises(ValueError, match="campaign"):
        remote.worker("e" * 40, 30, "xyz", campaign=group)
    for name in ("runtime", "../escape", "x;exit", "", "foo/bar"):
        with pytest.raises(ValueError):
            remote.Replay(name, "dense")
    with pytest.raises(ValueError):
        remote.Campaign((group.trials[1],) * 2)
    with pytest.raises(ValueError):
        remote.Campaign((group.trials[0],))

    def fake(ssh: list[str], token: str, script: str, target: Path, seconds: int) -> int:
        target.mkdir()
        (target / "done").write_text("0")
        return 0

    monkeypatch.setattr(remote, "execute", fake)
    root = tmp_path / "results"
    argv = ["--host", "fixture", "--full", "--commit", "e" * 40, "--output", str(root)]
    remote.main(argv, campaign=group)
    assert json.loads((root / "plan.json").read_text())["trials"][0]["frames"] == 40
    with pytest.raises(SystemExit):
        remote.main(argv, campaign=remote.Campaign(group.trials, lambda: "echo changed"))
