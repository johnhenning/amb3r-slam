"""Run a script or -m module with the optional DA3 dependencies."""

import os
import sys
import sysconfig
from importlib.util import find_spec
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Expected a script path or -m module")
    if find_spec("depth_anything_3") is None:
        raise SystemExit("DA3 is optional. Run with uv run --group da3 slam-da3 ...")
    env = os.environ.copy()
    if sys.platform == "darwin":
        # PyCOLMAP and Torch bundle distinct libomp copies. Bind both to Torch's
        # copy before importing either package, keeping duplicate checks enabled.
        lib = Path(sysconfig.get_path("platlib")) / "torch" / "lib"
        if not (lib / "libomp.dylib").is_file():
            raise SystemExit("Missing Torch libomp. Run uv sync --locked --group da3 first.")
        env["DYLD_LIBRARY_PATH"] = str(lib)
    os.execve(sys.executable, [sys.executable, *sys.argv[1:]], env)


if __name__ == "__main__":
    main()
