"""Mac-side GPU trial orchestration. Use only trusted Linux hosts and commits."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import shlex
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

MODEL = "e08cab65ca0ec38e7826075418411ab90cab4da3"
REPO = "https://github.com/johnhenning/slam-lab.git"


def colab_cli(adc: bool) -> list[str]:
    return ["colab", "--auth=adc"] if adc else ["colab"]


def transport(host: str | None, session: str, adc: bool = False) -> list[str]:
    if host:
        return ["ssh", "-T", "-o", "BatchMode=yes", "--", host]
    return [*colab_cli(adc), "ssh", "-s", session, "--"]


@dataclass(frozen=True)
class Replay:
    label: str
    pipeline: str
    frames: int | None = None

    def __post_init__(self) -> None:
        for value in (self.label, self.pipeline):
            if not re.fullmatch("[a-z][a-z0-9_-]{0,63}", value):
                raise ValueError("Invalid replay identifier")
        if self.label == "runtime":
            raise ValueError("Reserved artifact directory")
        if self.frames is not None and (type(self.frames) is not int or self.frames < 3):
            raise ValueError("Expected a positive frame cap of at least three")


@dataclass(frozen=True)
class Campaign:
    """Ordered process trials plus trusted, host-specific dependency setup."""

    trials: tuple[Replay, ...]
    provision: Callable[[], str] = lambda: ""

    def __post_init__(self) -> None:
        labels = {trial.label for trial in self.trials}
        if "replay" not in labels or len(labels) != len(self.trials):
            raise ValueError("Use unique labels including the required replay artifact")

    def commands(self, invocation: str) -> str:
        lines = [self.provision()]
        for trial in self.trials:
            extra = f" --max-frames {trial.frames}" if trial.frames else ""
            lines.append(f"echo Starting {trial.label}")
            lines.append(
                f'{invocation} --pipeline {trial.pipeline}{extra} --output "$out/{trial.label}"'
            )
        return "\n".join(lines) + "\n"


def worker(
    commit: str,
    frames: int | None,
    sequence: str,
    *,
    stride: int = 10,
    paced: bool = False,
    batched_graph: bool = False,
    hybrid_interval: int | None = None,
    overlap_keys: bool = False,
    trt_mlp: bool = False,
    install_opencv: bool = False,
    vggt: str | None = None,
    campaign: Campaign | None = None,
) -> str:
    """Run inside a unique attempt directory. Keep caches outside artifacts."""
    if campaign is not None and (vggt is not None or frames is not None or paced or overlap_keys):
        raise ValueError("A campaign supplies its own frame caps, tracking and release policies")
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Expected full commit SHA")
    if frames is not None and frames < 3:
        raise ValueError("Need three or more sampled frames")
    cap = "" if frames is None else f"--max-frames {frames}"
    if stride < 1:
        raise ValueError("Use positive stride")
    if stride != 10:
        cap += f" --stride {stride}"
    if paced:
        cap += " --paced"
    if batched_graph:
        cap += " --batched-graph"
    setup = ""
    if hybrid_interval is not None:
        if hybrid_interval < 2:
            raise ValueError("Hybrid interval must be >= 2")
        if install_opencv:
            setup += """apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends libopencv-video-dev libopencv-calib3d-dev
dpkg-query -W 'libopencv*' > "$out/opencv.txt"
"""
        setup += """sh native/build.sh "$PWD/track.so"
SLAM_TRACKER="$PWD/track.so" environments/da3/.venv/bin/python -m pytest -q tests/test_hybrid.py
"""
        cap += f" --native-tracker track.so --keyframe-interval {hybrid_interval}"
        if overlap_keys:
            cap += " --overlap-keys"
    elif overlap_keys or install_opencv:
        raise ValueError("Select a hybrid interval first")
    if trt_mlp:
        setup += """uv pip install --python environments/da3/.venv/bin/python --no-deps tensorrt-cu13==10.16.1.11 tensorrt-cu13-bindings==10.16.1.11 tensorrt-cu13-libs==10.16.1.11 --extra-index-url https://pypi.nvidia.com
uv pip list --python environments/da3/.venv/bin/python --format json > "$out/packages-trt.json"
SLAM_TRT=1 environments/da3/.venv/bin/python -m pytest -q tests/test_trt_mlp.py
"""
        cap += " --trt-mlp"
    bootstrap = f"""set -euo pipefail
out=$PWD/artifacts
cache=$HOME/.cache/slam-lab
mkdir -p "$cache"
export HF_HOME="$cache/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=0
nvidia-smi > "$out/hardware.txt"
df -h . >> "$out/hardware.txt"
lscpu >> "$out/hardware.txt"
git init -q source
cd source
git fetch -q --depth=1 {REPO} {commit}
git checkout -q --detach FETCH_HEAD
git rev-parse HEAD > "$out/commit"
test "$(cat "$out/commit")" = {commit}
sha256sum uv.lock > "$out/lock.sha256"
python3 -m pip install --disable-pip-version-check --target ../tools uv==0.13.6
export PATH="$PWD/../tools/bin:$PATH"
uv --version > "$out/uv.txt"
"""
    if vggt is not None:
        if vggt not in ("smoke", "defaults") or paced or batched_graph or setup:
            raise ValueError("Choose a VGGT protocol without DA3 options")
        return bootstrap + (
            f'bash scripts/vggt_cuda.sh "$out" "$cache" {shlex.quote(sequence)} {vggt} {cap.strip()}\n'
        )
    invocation = f"""environments/da3/.venv/bin/python -u scripts/benchmark_tum.py --device cuda --warmup --download \\
 --data "$cache/tum" --sequences {shlex.quote(sequence)} --revision {MODEL} {cap}"""
    # Older pending manifests identify the exact command text by SHA-256.
    commands = (
        campaign.commands(invocation)
        if campaign
        else f"""{invocation} \\
 --output "$out/replay"
"""
    )
    return (
        bootstrap
        + f"""export PYTHONPATH="$PWD/src"
sha256sum environments/da3/uv.lock >> "$out/lock.sha256"
uv sync --project environments/da3 --locked --extra gpu
uv pip list --python environments/da3/.venv/bin/python --format json > "$out/packages.json"
environments/da3/.venv/bin/python -u -c 'import torch
from slam_lab.diagnostics.gpu import cuda_monitor
print(torch.__version__,torch.version.cuda)
with cuda_monitor() as (hardware,sample):
    print(hardware)
    x = torch.arange(16, device="cuda").reshape(4,4).float()
    torch.testing.assert_close((x @ x.T).cpu(), x.cpu() @ x.cpu().T)
    print(sample())' > "$out/probe.txt"
{setup}{commands}"""
    )


def launch(directory: str, script: str, seconds: int) -> str:
    # mkdir is the idempotency guard if SSH drops after starting the job.
    task = f"""timeout -k 30 {seconds} bash -c {shlex.quote(script)}
status=$?
echo "$status" > artifacts/status
mv artifacts/status done
"""
    return f"""set -e
umask 077
mkdir -p .slam-lab
if mkdir {directory} 2>/dev/null; then
  cd {directory}
  mkdir artifacts
  nohup bash -c {shlex.quote(task)} </dev/null >artifacts/trial.log 2>&1 &
fi"""


def transfer(ssh: list[str], directory: str, target: Path) -> int:
    """Publish the trial atomically after a complete, regular-file-only transfer."""
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / "trial.tar.gz"
        with archive.open("wb") as stream:
            subprocess.run(
                [*ssh, f"cd {directory} && tar --exclude=runtime -czf - done artifacts"],
                stdout=stream,
                check=True,
                timeout=300,
                stdin=subprocess.DEVNULL,
            )
        bundle = Path(tmp) / "bundle"
        with tarfile.open(archive, "r:gz") as source:
            for entry in source:
                if not (entry.isfile() or entry.isdir()):
                    raise ValueError("Unexpected non-file in trial archive")
                source.extract(entry, bundle, filter="data")
        code = int((bundle / "done").read_text())
        if code == 0 and not list(bundle.glob("artifacts/replay/*/results.json")):
            raise ValueError("Missing replay metrics")
        bundle.rename(target)
        return code


def execute(ssh: list[str], token: str, script: str, target: Path, seconds: int) -> int:
    if not re.fullmatch("[a-f0-9]{16}", token):
        raise ValueError("Invalid attempt ID")
    directory = f".slam-lab/{token}"
    deadline = time.monotonic() + seconds + 120
    retryable = (subprocess.SubprocessError, tarfile.TarError, EOFError)
    for attempt in range(4):
        try:
            subprocess.run(
                [*ssh, launch(directory, script, seconds)],
                check=True,
                timeout=90,
                stdin=subprocess.DEVNULL,
            )
            wait = f"cd {directory} && while ! test -f done; do sleep 3; done"
            subprocess.run(
                [*ssh, wait],
                check=True,
                timeout=max(1, deadline - time.monotonic()),
                stdin=subprocess.DEVNULL,
            )
            return transfer(ssh, directory, target)
        except retryable:
            if attempt == 3 or time.monotonic() >= deadline:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def main(argv: Sequence[str] | None = None, *, campaign: Campaign | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adc",
        action="store_true",
        help="Use Google Application Default Credentials for all Colab commands",
    )
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", help="Existing SSH destination instead of a new Colab runtime")
    parser.add_argument("--gpu", choices=["L4", "T4"], default="L4")
    parser.add_argument(
        "--sequence",
        default="freiburg1_xyz",
        choices=[
            "freiburg1_xyz",
            "freiburg1_desk",
            "freiburg1_room",
            "freiburg3_long_office_household",
        ],
    )
    parser.add_argument(
        "--recover", action="store_true", help="Reconnect to the pending attempt in this output"
    )
    parser.add_argument("--hybrid-interval", type=int, help="Maximum frames between learned keys")
    parser.add_argument(
        "--vggt", choices=("defaults", "smoke"), help="Offline CUDA VGGT-SLAM with retrieval"
    )
    parser.add_argument("--overlap-keys", action="store_true")
    parser.add_argument("--trt-mlp", action="store_true")
    parser.add_argument("--stride", type=int, default=10, help="Sample every Nth source frame")
    parser.add_argument(
        "--paced", action="store_true", help="Follow sensor timestamps and measure deadlines"
    )
    parser.add_argument(
        "--batched-graph", action="store_true", help="Use vectorized graph residuals"
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1800)
    cap = parser.add_mutually_exclusive_group()
    cap.add_argument("--frames", type=int, default=8)
    cap.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    if min(args.repeats, args.timeout) < 1:
        parser.error("Use positive repeats and timeout")
    if args.stride < 1:
        parser.error("Use positive stride")
    script = worker(
        args.commit,
        None if args.full else args.frames,
        args.sequence,
        stride=args.stride,
        paced=args.paced,
        batched_graph=args.batched_graph,
        hybrid_interval=args.hybrid_interval,
        overlap_keys=args.overlap_keys,
        trt_mlp=args.trt_mlp,
        vggt=args.vggt,
        campaign=campaign,
        install_opencv=args.host is None and args.hybrid_interval is not None,
    )
    config = dict(
        commit=args.commit,
        host=args.host,
        gpu=None if args.host else args.gpu,
        script_sha256=hashlib.sha256(script.encode()).hexdigest(),
        sequence=args.sequence,
        frames=None if args.full else args.frames,
    )
    if args.stride != 10 or args.paced or args.batched_graph:
        config.update(stride=args.stride, paced=args.paced, batched_graph=args.batched_graph)
    if args.vggt:
        config.update(vggt=args.vggt)
    if args.hybrid_interval or args.trt_mlp:
        config.update(
            hybrid_interval=args.hybrid_interval,
            overlap_keys=args.overlap_keys,
            trt_mlp=args.trt_mlp,
        )
    if campaign is not None:
        config["trials"] = [asdict(t) for t in campaign.trials]
    root = args.output
    manifest = root / "plan.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            parser.error("Choose a new output for a changed plan")
    else:
        root.mkdir(parents=True)
        manifest.write_text(json.dumps(config, indent=2))
    session = "slam-" + secrets.token_hex(8)
    cli = colab_cli(args.adc)
    ssh = transport(args.host, session, args.adc)
    owned = False
    pending = root / "pending.json"
    if args.recover:
        record = json.loads(pending.read_text())
        token = record["token"]
        session = record["session"]
        if not args.host and not re.fullmatch("slam-[a-f0-9]{16}", session):
            parser.error("Invalid session")
        if not re.fullmatch("[a-f0-9]{16}", token):
            parser.error("Invalid pending ID")
        attempt = root / f"attempt-{token}"
        if not attempt.exists():
            code = transfer(transport(args.host, session, args.adc), f".slam-lab/{token}", attempt)
        else:
            code = int((attempt / "done").read_text())
        if not args.host:
            subprocess.run([*cli, "stop", "-s", session], check=True)
        pending.unlink()
        if code:
            raise RuntimeError(f"Recovered failed trial in {attempt}")
        attempt.rename(root / f"trial-{int(record['trial']):03d}")
        return
    if pending.exists():
        parser.error(f"Unretrieved attempt. Review {pending} before starting another session.")
    try:
        for i in range(1, args.repeats + 1):
            target = root / f"trial-{i:03d}"
            if (target / "done").is_file() and (target / "done").read_text().strip() == "0":
                continue
            if target.exists():
                raise FileExistsError(target)
            token = secrets.token_hex(8)
            if not args.host and not owned:
                print(f"Creating {session}", flush=True)
                subprocess.run([*cli, "new", "-s", session, "--gpu", args.gpu], check=True)
                owned = True
            print(f"Trial {i}, remote .slam-lab/{token}", flush=True)
            attempt = root / f"attempt-{token}"
            pending.write_text(
                json.dumps(dict(session=session if owned else None, token=token, trial=i))
            )
            code = execute(ssh, token, script, attempt, args.timeout)
            pending.unlink()
            if code:
                raise RuntimeError(f"Trial exited {code}. See {attempt}/artifacts/trial.log")
            attempt.rename(target)
    finally:
        if owned:
            if pending.exists():
                print(
                    f"Transfer incomplete. Recover promptly from {session} using {pending}, then stop it."
                )
            else:
                subprocess.run([*cli, "stop", "-s", session], check=True)


if __name__ == "__main__":
    main()
