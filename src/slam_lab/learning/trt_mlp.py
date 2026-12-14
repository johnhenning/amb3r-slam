"""Optional TensorRT 10 execution of DA3-Small DINO MLPs on CUDA."""

import hashlib
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
from torch import nn

WIDTH = 384
MAX_ROWS = 32768


def build_engine(trt: ModuleType, logger: object, *, tune: bool = False) -> bytes:
    """One plan with per-block weight inputs, avoiding twelve separate builds."""
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 5 if tune else 2
    profile = builder.create_optimization_profile()
    x = net.add_input("x", trt.float16, (-1, WIDTH))
    profile.set_shape("x", (1, WIDTH), (436 if tune else 432, WIDTH), (MAX_ROWS, WIDTH))
    config.add_optimization_profile(profile)

    def linear(a: object, name: str, n: int, m: int) -> object:
        w = net.add_input(name + "w", trt.float16, (m, n))
        b = net.add_input(name + "b", trt.float16, (1, m))
        mm = trt.MatrixOperation
        # Express FP32 accumulation explicitly. Otherwise the selected tactic
        # can accumulate 1536 products in FP16 and fail the parity check.
        inputs = net.add_cast(a, trt.float32).get_output(0)
        weights = net.add_cast(w, trt.float32).get_output(0)
        b = net.add_cast(b, trt.float32).get_output(0)
        y = net.add_matrix_multiply(inputs, mm.NONE, weights, mm.TRANSPOSE).get_output(0)
        return net.add_elementwise(y, b, trt.ElementWiseOperation.SUM).get_output(0)

    y = linear(x, "a", WIDTH, WIDTH * 4)
    # Exact GELU in float32. Keep the intermediate constants alive through build.
    half = np.array([[0.5]], np.float32)
    inv = np.array([[2**-0.5]], np.float32)
    f = y

    def mul(a: object, b: object) -> object:
        return net.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    scaled = mul(f, net.add_constant((1, 1), inv).get_output(0))
    erf = net.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
    summed = net.add_elementwise(f, mul(f, erf), trt.ElementWiseOperation.SUM).get_output(0)
    gelu = mul(summed, net.add_constant((1, 1), half).get_output(0))
    out = linear(net.add_cast(gelu, trt.float16).get_output(0), "b", WIDTH * 4, WIDTH)
    out = net.add_cast(out, trt.float16).get_output(0)
    setattr(out, "name", "out")
    net.mark_output(out)
    plan = builder.build_serialized_network(net, config)
    if plan is None:
        raise RuntimeError("TensorRT MLP build failed")
    return bytes(plan)


class Executor:
    """A single model uses one CUDA stream and context, serialized by its owner."""

    def __init__(self, trt: ModuleType, logger: object, plan: object) -> None:
        self.logger = logger
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError("Failed to load TensorRT engine on this device")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.calls = 0

    def run(self, x: torch.Tensor, weights: dict[str, torch.Tensor]) -> torch.Tensor:
        if (
            not x.is_cuda
            or x.device != self.stream.device
            or x.shape[-1] != WIDTH
            or not (0 < x.numel() // WIDTH <= MAX_ROWS)
        ):
            raise ValueError("DA3 MLP input outside TensorRT CUDA profile")
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            flat = x.reshape(-1, WIDTH).to(torch.float16).contiguous()
            x.record_stream(self.stream)
            out = torch.empty_like(flat)
            if not self.context.set_input_shape("x", tuple(flat.shape)):
                raise RuntimeError("TensorRT rejected shape")
            for name, t in {"x": flat, "out": out, **weights}.items():
                if not self.context.set_tensor_address(name, t.data_ptr()):
                    raise RuntimeError(f"TensorRT rejected {name}")
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT enqueue failed")
            result = out.reshape_as(x).to(x.dtype)
        caller.wait_stream(self.stream)
        result.record_stream(caller)
        self.calls += 1
        return result


class CapturedMLP:
    """Single immutable TensorRT context per graph. Warm up before workers start."""

    def __init__(self, owner: Executor, x: torch.Tensor, weights: dict[str, torch.Tensor]) -> None:
        self.owner = owner
        self.context = owner.engine.create_execution_context()
        self.weights = weights
        self.calls = 0
        stream = owner.stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.input = x.reshape(-1, WIDTH).to(torch.float16).contiguous().clone()
            self.output = torch.empty_like(self.input)
            x.record_stream(stream)
            if not self.context.set_input_shape("x", tuple(self.input.shape)):
                raise RuntimeError("Invalid graph shape")
            for name, tensor in {"x": self.input, "out": self.output, **weights}.items():
                if not self.context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f"Invalid graph binding {name}")
            # Flush deferred shape updates outside capture.
            if not self.context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT graph warmup failed")
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                if not self.context.execute_async_v3(stream.cuda_stream):
                    raise RuntimeError("TensorRT capture failed")

    def run(self, x: torch.Tensor) -> torch.Tensor:
        caller = torch.cuda.current_stream()
        stream = self.owner.stream
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            self.input.copy_(x.reshape(-1, WIDTH))
            x.record_stream(stream)
            self.graph.replay()
            # Caller owns the result even when it is already FP16.
            result = self.output.reshape_as(x).to(dtype=x.dtype, copy=True)
        caller.wait_stream(stream)
        result.record_stream(caller)
        self.calls += 1
        return result


class FeedForward(nn.Module):
    def __init__(self, original: nn.Module, executor: Executor) -> None:
        super().__init__()
        if (
            original.training
            or type(original.act) is not nn.GELU
            or original.act.approximate != "none"
        ):
            raise ValueError("Expected eval-mode DINO GELU MLP")
        self.executor = executor
        self.capture_next = False
        self.graph: CapturedMLP | None = None
        if not isinstance(original.fc1, nn.Linear) or not isinstance(original.fc2, nn.Linear):
            raise ValueError("Expected linear projections")
        self.weights = {}
        for name, t, shape in [
            ("aw", original.fc1.weight, (4 * WIDTH, WIDTH)),
            ("ab", original.fc1.bias, (4 * WIDTH,)),
            ("bw", original.fc2.weight, (WIDTH, 4 * WIDTH)),
            ("bb", original.fc2.bias, (WIDTH,)),
        ]:
            if t is None or tuple(t.shape) != shape or t.device != executor.stream.device:
                raise ValueError("Expected DA3-Small weights on current CUDA device")
            self.weights[name] = t.detach().half().contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.capture_next:
            self.capture_next = False
            expected = self.executor.run(x, self.weights)
            candidate = CapturedMLP(self.executor, x, self.weights)
            actual = candidate.run(x)
            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.002)
            self.graph = candidate
            return actual
        if (
            self.graph is not None
            and x.device == self.graph.input.device
            and x.shape[-1] == WIDTH
            and x.numel() == self.graph.input.numel()
        ):
            return self.graph.run(x)
        return self.executor.run(x, self.weights)


def arm_graphs(model: nn.Module) -> None:
    targets = [m for m in model.modules() if isinstance(m, FeedForward)]
    if len(targets) != 12 or any(m.graph is not None for m in targets):
        raise ValueError("Expected twelve uncaptured TensorRT blocks")
    for m in targets:
        m.capture_next = True


def graph_stats(model: nn.Module) -> dict[str, int]:
    graphs = [
        m.graph for m in model.modules() if isinstance(m, FeedForward) and m.graph is not None
    ]
    if len(graphs) != 12:
        raise RuntimeError("Incomplete graph capture")
    return {
        "blocks": len(graphs),
        "rows": int(graphs[0].input.shape[0]),
        "replays_excluding_probes": sum(g.calls - 1 for g in graphs),
    }


def read_trusted_engine(path: Path, digest: str) -> bytes:
    """Call only for a trusted local engine with an independently recorded digest."""
    data = path.read_bytes()
    if not data or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("TensorRT engine digest mismatch")
    return data


@torch.inference_mode()
def install(
    models: list[Any],
    *,
    tune: bool = False,
    save: Path | None = None,
    load: Path | None = None,
    digest: str | None = None,
) -> dict[str, Any]:
    """Check each candidate against its PyTorch module before replacing any."""
    if (load is None) != (digest is None) or (load is not None and (tune or save is not None)):
        raise ValueError("Provide either build options or a trusted engine with its SHA-256")
    if save is not None and save.exists():
        raise FileExistsError(save)
    trt = import_module("tensorrt")
    logger = trt.Logger(trt.Logger.ERROR)
    plan = (
        build_engine(trt, logger, tune=tune)
        if load is None
        else read_trusted_engine(load, digest or "")
    )
    replacements = []
    errors = []
    probe = torch.randn(2, 109, WIDTH, device="cuda")
    for model in models:
        executor = Executor(trt, logger, plan)
        blocks = [
            m
            for m in model.modules()
            if type(m).__module__.endswith("dinov2.layers.block") and hasattr(m, "mlp")
        ]
        if len(blocks) != 12:
            raise ValueError(f"Expected 12 DINO blocks, found {len(blocks)}")
        for block in blocks:
            candidate = FeedForward(block.mlp, executor)
            expected = block.mlp(probe)
            actual = candidate(probe)
            error = float((actual - expected).norm() / expected.norm().clamp_min(1e-8))
            if not np.isfinite(error) or error > 0.01:
                raise ValueError(f"MLP relative error {error}")
            errors.append(error)
            replacements.append((block, candidate))
    if save is not None:
        with save.open("xb") as file:
            file.write(plan)
    for block, candidate in replacements:
        block.mlp = candidate
    return {
        "version": trt.__version__,
        "engine_sha256": hashlib.sha256(plan).hexdigest(),
        "engine_bytes": len(plan),
        "engine_source": "trusted-local" if load else "built",
        "builder_level": None if load else (5 if tune else 2),
        "opt_rows": None if load else (436 if tune else 432),
        "precision": "FP16 inputs, FP32 accumulation and GELU",
        "blocks": len(replacements),
        "max_probe_relative_l2": max(errors),
    }
