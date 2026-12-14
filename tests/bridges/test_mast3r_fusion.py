from pathlib import Path

import numpy as np
import pytest

from slam_lab.bridges.mast3r_fusion import parse_updates


def test_revisions_and_frame_ids(tmp_path: Path) -> None:
    stamps = [1403715273262142976 + i * 10**8 for i in range(4)]
    path = tmp_path / "updates"
    rows = np.zeros((4, 17))
    for i, index in enumerate([0, 1, 1, 3]):
        rows[i, [0, 1, 7, 8, 15, 16]] = [stamps[index] / 1e9, i, 1, 2, index, i == 2]
    np.savetxt(path, rows)
    trajectory = parse_updates(path, stamps)
    np.testing.assert_array_equal(trajectory.poses[:, 0, 3], [0, 2, 3])
    np.testing.assert_array_equal(trajectory.timestamps, [stamps[i] / 1e9 for i in (0, 1, 3)])
    for field, value in ((0, 0), (15, 4), (7, 0), (8, -1), (16, 2)):
        invalid = rows.copy()
        invalid[0, field] = value
        np.savetxt(path, invalid)
        with pytest.raises(ValueError):
            parse_updates(path, stamps)


def test_staged_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from slam_lab.bridges.mast3r_fusion import Mast3rFusion
    from slam_lab.sensors import RGB, Calibration, Imu, Packet

    monkeypatch.setattr("slam_lab.bridges.mast3r_fusion.verify_checkout", lambda *_: None)
    (tmp_path / "config").mkdir()
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "config/base_euroc.yaml").write_text("dataset:\n  subsample: 2\n")
    (tmp_path / "main.py").write_text("""
from pathlib import Path
import sys
root=Path(sys.argv[sys.argv.index('--dataset')+1])
assert '--no-viz' in sys.argv and (root/'mav0/imu0/data.csv').is_file()
assert 'subsample: 1' in Path('config.yaml').read_text()
assert sys.argv[sys.argv.index('--end_at')+1]=='3'
with open('updates.txt','w') as stream:
    for i,row in enumerate((root/'mav0/cam0/data.csv').read_text().splitlines()):
        stamp,name=row.split(',')
        assert (root/'mav0/cam0/data'/name).exists()
        print(int(stamp)/1e9,0,0,0,0,0,0,1,1,0,0,0,0,0,0,i,0,file=stream)
""")
    rig = {
        "camera": Calibration("rgb", np.eye(4), "cam", 0, np.eye(3), (3, 3), distortion=(0.0,) * 4),
        "imu": Calibration("imu", np.eye(4), "imu", 0),
    }
    adapter = Mast3rFusion(tmp_path / "out", rig, tmp_path, Path(sys.executable))
    for i in range(3):
        adapter.push(Packet("imu", i * 10**9, Imu(np.ones(3), np.ones(3))))
        adapter.push(Packet("camera", i * 10**9, RGB(np.zeros((3, 3, 3), np.uint8))))
    np.testing.assert_array_equal(adapter.finish().timestamps, np.arange(3))
    adapter.close()
