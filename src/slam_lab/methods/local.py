"""Local CPU method factories. Optional model libraries load only on construction."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..contracts import JsonObject
    from ..experiments import SlamApproach
    from ..sensors import Rig, SensorApproach
    from ..types import GeometryModel


def rgbd(output: Path, rig: Rig | None, config: JsonObject) -> SensorApproach:
    """Track one registered RGB-D camera without a checkpoint or method options."""
    if rig is None:
        raise ValueError("RGB-D requires a calibrated rig")
    if not isinstance(config, dict) or config:
        raise ValueError("RGB-D takes an empty configuration")

    from ..rgbd import RGBDOdometry

    return RGBDOdometry(rig)


def checkpoint_files(path: Path) -> tuple[Path, ...]:
    """Return the local Torch file or both DA3 files required for loading and hashing."""
    if path.is_file():
        return (path,)
    files = (path / "config.json", path / "model.safetensors")
    if not path.is_dir() or not all(p.is_file() for p in files):
        raise ValueError("Expected a local Torch file or complete DA3 checkpoint directory")
    return files


def amber(output: Path, rig: Rig | None, config: JsonObject) -> SlamApproach:
    """Create independent monocular models from one trusted local CPU checkpoint."""
    if rig is not None:
        raise ValueError("Monocular AMB3R expects no rig")
    allowed = {"checkpoint", "execution_mode", "window", "stride", "resolution"}
    if not isinstance(config, dict) or config.keys() - allowed:
        raise ValueError("Unknown AMB3R configuration")
    files = amber_assets(config)
    mode = config.get("execution_mode", "concurrent")
    if mode not in ("sequential", "concurrent"):
        raise ValueError("Expected sequential or concurrent execution_mode")
    window = config.get("window", 12)
    stride = config.get("stride", 3)
    if type(window) is not int or type(stride) is not int:
        raise ValueError("Expected integer window and stride")
    da3 = len(files) == 2
    path = files[0].parent if da3 else files[0]
    resolution = config.get("resolution", 168)
    if type(resolution) is not int or resolution < 14 or resolution % 14:
        raise ValueError("DA3 resolution must be a positive multiple of 14")
    if not da3 and "resolution" in config:
        raise ValueError("Torch uses the checkpoint image size")

    from ..adapters import DA3Model, TorchModel
    from ..approaches import AmberApproach
    from ..backend import SlamConfig

    settings = SlamConfig(window=window, stride=stride)

    def load() -> GeometryModel:
        if da3:
            return DA3Model(str(path), "cpu", resolution)
        return TorchModel(path)

    return AmberApproach(output, load(), load(), settings, asynchronous=mode == "concurrent")


def amber_assets(config: JsonObject) -> tuple[Path, ...]:
    """Identify the checkpoint files used by both CPU models."""
    checkpoint = config.get("checkpoint")
    if not isinstance(checkpoint, str) or not checkpoint.strip() or "\0" in checkpoint:
        raise ValueError("Provide a local checkpoint path")
    return checkpoint_files(Path(checkpoint).resolve())
