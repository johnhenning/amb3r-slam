from pathlib import Path

import cv2
import numpy as np
import pytest

from slam_lab.sensors import RGBD
from slam_lab.streams.tum import TumRGBD


@pytest.fixture
def sequence(tmp_path: Path) -> Path:
    root = tmp_path / "rgbd_dataset_freiburg1_fixture"
    root.mkdir()
    # The first colour frame has no matching depth and must never be decoded.
    (root / "rgb.txt").write_text(
        "0 missing.png\n" + "".join(f"{i}.0 rgb.png\n" for i in range(1, 7))
    )
    (root / "depth.txt").write_text("".join(f"{i}.015 depth.png\n" for i in range(1, 7)))
    return root


def write_images(root: Path) -> None:
    image = np.full((480, 640, 3), (1, 2, 3), np.uint8)
    assert cv2.imwrite(str(root / "rgb.png"), image)
    assert cv2.imwrite(str(root / "depth.png"), np.full((480, 640), 7500, np.uint16))


def test_delayed_images_and_reference(sequence: Path) -> None:
    source = TumRGBD(sequence)
    assert source.config == {
        "source_rgb": 7,
        "source_depth": 6,
        "drop_depth": 0,
        "period": 30,
        "units_per_meter": 5000,
        "pair_tolerance_ms": 20,
    }
    write_images(sequence)
    first = next(source.packets())
    first.validate(source.rig)
    assert first.sensor == "camera" and first.stamp_ns == 1_000_000_000
    assert isinstance(first.value, RGBD)
    assert first.value.depth_stamp_ns == 1_015_000_000
    np.testing.assert_array_equal(first.value.image[0, 0], [3, 2, 1])
    assert first.value.depth.dtype == np.float32 and first.value.depth[0, 0] == 1.5
    assert len(list(source.packets())) == 6
    with pytest.raises(FileNotFoundError):
        source.reference()
    (sequence / "groundtruth.txt").write_text("0.8 0 0 0 0 0 0 1\n")
    times, poses = source.reference()
    np.testing.assert_array_equal(times, [0.8])
    np.testing.assert_array_equal(poses[0], np.eye(4))


def test_subsampling_preserves_outage_phase(sequence: Path) -> None:
    write_images(sequence)
    source = TumRGBD(sequence, stride=2, max_frames=2, drop_depth=2, period=3)
    assert source.config["sampling_stride"] == 2 and source.config["max_frames"] == 2
    np.testing.assert_array_equal(source.paired_indices, [1, 3])
    np.testing.assert_array_equal(source.outages, [True, False])
    for _ in range(2):
        a, b = source.packets()
        assert (a.stamp_ns, b.stamp_ns) == (1_000_000_000, 3_000_000_000)
        assert isinstance(a.value, RGBD) and isinstance(b.value, RGBD)
        assert not a.value.depth.any() and b.value.depth.all()
        np.testing.assert_array_equal(a.value.image, b.value.image)


def test_invalid_configuration_and_inputs(sequence: Path) -> None:
    with pytest.raises(ValueError, match="Freiburg 1"):
        TumRGBD(sequence.parent)
    with pytest.raises(ValueError, match="max_frames"):
        TumRGBD(sequence, max_frames=0)
    with pytest.raises(ValueError, match="stride"):
        TumRGBD(sequence, stride=0)
    with pytest.raises(ValueError, match="period"):
        TumRGBD(sequence, drop_depth=2, period=2)
    write_images(sequence)
    assert cv2.imwrite(str(sequence / "depth.png"), np.zeros((480, 640), np.uint8))
    with pytest.raises(ValueError, match="depth PNG"):
        next(TumRGBD(sequence).packets())
    (sequence / "depth.txt").write_text("1 depth.png\n1 depth.png\n")
    with pytest.raises(ValueError, match="timestamps"):
        TumRGBD(sequence)
