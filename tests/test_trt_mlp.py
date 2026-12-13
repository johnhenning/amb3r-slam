import os
from importlib import import_module

import pytest
import torch
from torch import nn

from slam_lab.trt_mlp import WIDTH, Executor, FeedForward, build_engine


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(WIDTH, WIDTH * 4)
        self.fc2 = nn.Linear(WIDTH * 4, WIDTH)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def test_reject_training() -> None:
    with pytest.raises(ValueError, match="eval-mode"):
        FeedForward(MLP(), object.__new__(Executor))


@pytest.mark.skipif(not os.getenv("SLAM_TRT"), reason="Requires CUDA and TensorRT")
@pytest.mark.parametrize("build", range(3))
def test_engine(build: int) -> None:
    trt = import_module("tensorrt")
    logger = trt.Logger(trt.Logger.ERROR)
    executor = Executor(trt, logger, build_engine(trt, logger))
    torch.manual_seed(0)

    model = MLP().eval().cuda()
    fast = FeedForward(model, executor)
    for n in [1, 109, 432, 1600]:
        x = torch.randn(1, n, WIDTH, device="cuda")
        torch.testing.assert_close(fast(x), model(x), atol=0.002, rtol=0.002)
    assert executor.calls == 4, f"build {build}"
