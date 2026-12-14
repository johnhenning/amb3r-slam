"""A local EuRoC replay probe, independent of external solvers and checkpoints."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from slam_lab.contracts import JsonObject
from slam_lab.evaluation import read_tum
from slam_lab.experiments import Trajectory
from slam_lab.methods import Method, replay
from slam_lab.sensors import RGB, Imu, Packet, Rig


def test_mono_stride_preserves_imu_and_camera_reference(tmp_path: Path) -> None:
    data = tmp_path / "fixture"
    cam = data / "mav0/cam0"
    imu = data / "mav0/imu0"
    truth = data / "mav0/state_groundtruth_estimate0"
    (cam / "data").mkdir(parents=True)
    imu.mkdir()
    truth.mkdir()
    transform = np.eye(4)
    transform[0, 3] = 0.125
    (cam / "sensor.yaml").write_text(
        yaml.safe_dump(
            {
                "camera_model": "pinhole",
                "distortion_model": "radial-tangential",
                "distortion_coefficients": [0] * 4,
                "resolution": [4, 3],
                "intrinsics": [2, 2, 1, 1],
                "T_BS": {"data": transform.flatten().tolist()},
            }
        )
    )
    noise = {
        "gyroscope_noise_density": 0.01,
        "gyroscope_random_walk": 0.02,
        "accelerometer_noise_density": 0.03,
        "accelerometer_random_walk": 0.04,
    }
    (imu / "sensor.yaml").write_text(
        yaml.safe_dump(
            {
                **noise,
                "rate_hz": 200,
                "T_BS": {"data": np.eye(4).flatten().tolist()},
            }
        )
    )

    # Eight raw frames let the test distinguish a pre-stride cap from a post-stride cap.
    times = [1_000_000_000 + i * 50_000_000 for i in range(8)]
    for i in range(8):
        Image.new("RGB", (4, 3), (i, 0, 0)).save(cam / f"data/{i}.png")
    (cam / "data.csv").write_text("".join(f"{t},{i}.png\n" for i, t in enumerate(times)))
    (truth / "data.csv").write_text(
        "".join(f"{t},{i},{i * i},0,1,0,0,0\n" for i, t in enumerate(times))
    )
    inertial = list(range(times[0], times[-1], 5_000_000))
    (imu / "data.csv").write_text("".join(f"{t},0,0,0,0,0,9.81\n" for t in inertial))

    images: list[tuple[int, int]] = []
    received: list[int] = []

    class Probe:
        def push(self, packet: Packet) -> None:
            if isinstance(packet.value, Imu):
                received.append(packet.stamp_ns)
            else:
                assert isinstance(packet.value, RGB)
                images.append((packet.stamp_ns, int(packet.value.image[0, 0, 0])))

        def finish(self) -> Trajectory:
            poses = np.repeat(np.eye(4)[None], len(images), axis=0)
            for pose, (_, value) in zip(poses, images, strict=True):
                pose[:2, 3] = [value, value**2]
            return Trajectory(np.array([t / 1e9 for t, _ in images]), poses)

        def close(self) -> None:
            pass

    def factory(output: Path, rig: Rig | None, config: JsonObject) -> Probe:
        assert rig is not None and rig["camera"].kind == "rgb" and rig["imu"].kind == "imu"
        assert config["imu_noise"] == {**noise, "update_rate": 200}
        return Probe()

    output = tmp_path / "run"
    method = Method("probe", "rev", "euroc-mono-imu", factory, imu_noise=True)
    with pytest.raises(ValueError, match="3 sampled"):
        replay(method, data, output, stride=2, max_frames=4)
    with pytest.raises(ValueError, match="10 sampled"):
        replay(Method("long", "rev", "euroc-mono-imu", factory, min_camera_frames=10), data, output)
    assert not output.exists()
    replay(method, data, output, stride=2, max_frames=6)
    assert images == [(times[i], i) for i in (0, 2, 4)]
    # Include the first bounding IMU packet after raw frame 5, even though frame 4 was last sampled.
    assert received == inertial[:52]
    _, reference = read_tum(output / "reference.tum")
    np.testing.assert_allclose(reference[:, 0, 3], np.arange(8) + 0.125)
