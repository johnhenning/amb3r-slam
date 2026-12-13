from pathlib import Path

import numpy as np
import pytest

from amber_slam.vggt_approach import parse_poses


def test_export_preserves_timestamps_and_coverage(tmp_path: Path) -> None:
    path = tmp_path / "poses.txt"
    path.write_text(
        "0 0 0 0 0 0 0 1\n"
        "2 1 0 0 0 0 0 1\n"
        "2 2 0 0 0 0 0 1\n"
        "3 3 0 0 0 0 0 1\n"
    )
    times = [1000.123456789, 1000.2, 1000.3, 1000.4]
    result = parse_poses(path, times)
    np.testing.assert_array_equal(result.timestamps, np.asarray(times)[[0, 2, 3]])
    np.testing.assert_allclose(result.poses[:, 0, 3], [0, 2, 3])


@pytest.mark.parametrize("bad_row", ["4 0 0 0 0 0 0 1", "1.5 0 0 0 0 0 0 1", "1 0 0 0 0 0 0 0"])
def test_rejects_invalid_export(tmp_path: Path, bad_row: str) -> None:
    path = tmp_path / "poses.txt"
    path.write_text("0 0 0 0 0 0 0 1\n2 0 0 0 0 0 0 1\n" + bad_row)
    with pytest.raises(ValueError):
        parse_poses(path, [1.0, 2.0, 3.0])
