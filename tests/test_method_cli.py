"""Exercise the same catalog as the installed console script."""

import json
from pathlib import Path

import pytest

from slam_lab.cli import main
from slam_lab.methods import builtins, replay


def test_discovery(capsys: pytest.CaptureFixture[str]) -> None:
    main(["methods", "--plugin", "scripts.examples.range_plugin:provide"])
    catalog = {m["name"]: m for m in json.loads(capsys.readouterr().out)["methods"]}
    assert catalog["near-field"]["profile"] == catalog["rgbd"]["profile"]
    assert catalog["amber"]["requires"] == ["checkpoint"]
    assert catalog["openvins"]["profile"] == "euroc-stereo-imu"
    assert catalog["foundation-vio"]["imu_noise"]
    assert catalog["vggt"]["alignment"] == "sim3"
    assert catalog["mast3r-fusion"]["stride"] == 2
    with pytest.raises(ValueError):
        builtins().get("near-field")


def test_invalid_requests(tmp_path: Path) -> None:
    methods = builtins()
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Missing"):
        replay(methods.get("amber"), tmp_path, out)
    with pytest.raises(ValueError, match="stride"):
        replay(methods.get("rgbd"), tmp_path, out, stride=0)
    with pytest.raises(ValueError, match="provider"):
        methods.load("untrusted.py")
    with pytest.raises(SystemExit):
        main(["replay", "--method", "missing", "--data", ".", "--output", str(out)])
    assert not out.exists()


def test_solver_provenance(tmp_path: Path) -> None:
    catalog = builtins()
    for key, field, names in (
        ("openvins", "binary", [tmp_path.name]),
        ("foundation-vio", "checkpoint", ["config.json", "model.safetensors"]),
        ("mast3r-fusion", "checkout", ["MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"]),
    ):
        assets = catalog.get(key).assets
        assert assets is not None
        assert [path.name for path in assets({field: str(tmp_path)})] == names
    assert catalog.get("foundation-vio").min_camera_frames == 10
