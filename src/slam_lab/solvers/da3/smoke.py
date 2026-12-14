"""Run the real DA3 CPU inference path on synthetic views without downloading weights."""


def main() -> None:
    from unittest.mock import patch

    import numpy as np
    import torch
    from depth_anything_3.api import DepthAnything3

    from slam_lab.adapters import DA3Model
    from slam_lab.types import Frame

    torch.manual_seed(17)
    torch.set_num_threads(2)
    rng = np.random.default_rng(17)
    frames = [
        Frame(i, i / 30, rng.integers(0, 256, (126, 168, 3), dtype=np.uint8)) for i in range(2)
    ]
    network = DepthAnything3(model_name="da3-small")
    with patch.object(DepthAnything3, "from_pretrained", return_value=network):
        adapter = DA3Model(device="cpu", resolution=168)
    result = adapter.reconstruct(frames, reference=1).validate(2)
    np.testing.assert_allclose(result.poses[1], np.eye(4), atol=1e-5)
    print(f"NumPy {np.__version__}, random DA3-Small CPU depth shape {result.depth.shape}")


if __name__ == "__main__":
    main()
