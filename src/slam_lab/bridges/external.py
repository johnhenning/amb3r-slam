"""Trusted, pinned external programs. Linux processes run in a private session."""

import math
import os
import signal
import subprocess
from pathlib import Path


def verify_checkout(root: Path, expected: str) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    if (
        Path(git("rev-parse", "--show-toplevel")).resolve() != root.resolve()
        or git("rev-parse", "HEAD") != expected
    ):
        raise ValueError(f"Expected checkout at {expected}")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Checkout has tracked modifications")


def run_child(command: list[str], root: Path, log: Path, timeout: float) -> None:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid subprocess timeout")
    with (
        log.open("xb") as stream,
        subprocess.Popen(
            command,
            cwd=root,
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        ) as child,
    ):
        try:
            status = child.wait(timeout=timeout)
            if status:
                raise subprocess.CalledProcessError(status, command)
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
