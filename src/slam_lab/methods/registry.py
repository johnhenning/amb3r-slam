"""Explicit method discovery. Only user-selected Python providers are imported."""

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Literal, get_args

from ..contracts import JsonObject
from ..experiments import SlamApproach
from ..sensors import Rig, SensorApproach

type Profile = Literal["tum-rgb", "tum-rgbd", "euroc-mono-imu", "euroc-stereo-imu"]
type Factory = Callable[[Path, Rig | None, JsonObject], SlamApproach | SensorApproach]


@dataclass(frozen=True)
class Method:
    """A versioned factory bound to an input and scoring protocol."""

    name: str
    revision: str
    profile: Profile
    factory: Factory
    stride: int = 1
    requires: tuple[str, ...] = ()
    imu_noise: bool = False
    assets: Callable[[JsonObject], tuple[Path, ...]] | None = None
    min_camera_frames: int = 3

    def __post_init__(self) -> None:
        if not re.fullmatch("[a-z][a-z0-9_-]*", self.name) or not self.revision.strip():
            raise ValueError("Invalid method name or revision")
        if self.profile not in get_args(Profile.__value__) or not callable(self.factory):
            raise ValueError("Invalid input profile or factory")
        if type(self.stride) is not int or self.stride < 1:
            raise ValueError("Invalid stride")
        if type(self.min_camera_frames) is not int or self.min_camera_frames < 3:
            raise ValueError("Need at least three sampled camera frames")
        if self.imu_noise and not self.profile.startswith("euroc-"):
            raise ValueError("IMU calibration requires EuRoC")

    def describe(self) -> JsonObject:
        return dict(
            name=self.name,
            revision=self.revision,
            profile=self.profile,
            stride=self.stride,
            requires=self.requires,
            imu_noise=self.imu_noise,
            min_camera_frames=self.min_camera_frames,
            alignment="sim3" if self.profile == "tum-rgb" else "se3",
        )


class Registry:
    """An independent catalog per experiment or CLI invocation."""

    def __init__(self) -> None:
        self._methods: dict[str, Method] = {}

    def register(self, method: Method) -> None:
        if not isinstance(method, Method):
            raise TypeError("Expected a Method")
        if method.name in self._methods:
            raise ValueError(f"Duplicate method: {method.name}")
        self._methods[method.name] = method

    def load(self, provider: str) -> None:
        """Invoke a trusted zero-argument provider from an installed module."""
        module, _, attr = provider.partition(":")
        if not attr.isidentifier() or not all(p.isidentifier() for p in module.split(".")):
            raise ValueError("Expected module:provider")
        self.register(getattr(import_module(module), attr)())

    def get(self, name: str) -> Method:
        if name not in self._methods:
            raise ValueError(
                f"Unknown method {name!r}. Available: {', '.join(sorted(self._methods))}"
            )
        return self._methods[name]

    def describe(self) -> list[JsonObject]:
        return [self.get(key).describe() for key in sorted(self._methods)]


def source_revision() -> str:
    """Content identity works in both a wheel and a checkout."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def builtins() -> Registry:
    """List local and externally provisioned methods without loading weights."""
    from . import bridges, local

    rev = source_revision()
    registry = Registry()
    for method in (
        Method("rgbd", rev, "tum-rgbd", local.rgbd),
        Method(
            "amber", rev, "tum-rgb", local.amber, 10, ("checkpoint",), assets=local.amber_assets
        ),
        Method(
            "vggt",
            "35327ac28b7d193df9ccc39ba6346052bb6f1207",
            "tum-rgb",
            bridges.vggt,
            10,
            ("checkout", "python"),
        ),
        Method(
            "openvins",
            "69488123ed9362dd44b6f28e7f4680abbff1442b",
            "euroc-stereo-imu",
            bridges.openvins,
            1,
            ("checkout", "binary"),
            assets=bridges.openvins_assets,
        ),
        Method(
            "foundation-vio",
            "a4148a6c6769a4cd16be3ab8908cf34939ec1f89",
            "euroc-mono-imu",
            bridges.foundation_vio,
            4,
            ("checkout", "python", "checkpoint"),
            imu_noise=True,
            assets=bridges.foundation_assets,
            min_camera_frames=10,
        ),
        Method(
            "mast3r-fusion",
            "f4469ea8e05a9b556611033871b94c3da3cb5164",
            "euroc-mono-imu",
            bridges.mast3r_fusion,
            2,
            ("checkout", "python"),
            assets=bridges.mast3r_assets,
        ),
    ):
        registry.register(method)
    return registry
