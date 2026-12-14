"""Run a script or -m module in the synced DA3 environment from the repo root."""

import os
import sys
import sysconfig
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Expected a script path or -m module")
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    if sys.platform == "darwin":
        # PyCOLMAP and Torch bundle distinct libomp copies. Bind both to Torch's
        # copy before importing either package, keeping duplicate checks enabled.
        lib = Path(sysconfig.get_path("platlib")) / "torch" / "lib"
        if not (lib / "libomp.dylib").is_file():
            raise SystemExit("Missing Torch libomp. Sync the locked DA3 project first.")
        env["DYLD_LIBRARY_PATH"] = str(lib)
    os.execve(sys.executable, [sys.executable, *sys.argv[1:]], env)


if __name__ == "__main__":
    main()
