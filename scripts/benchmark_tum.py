"""Run the TUM baseline on CPU or CUDA; downloads require an explicit --download."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import time
import urllib.request
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from slam_lab.benchmark import (
    TUM_SEQUENCES,
    environment_metadata,
    run_tum_sequence,
    sha256_file,
    write_report,
)
from slam_lab.diagnostics.gpu import cuda_monitor
from slam_lab.pipeline import PRESETS, resolve
from slam_lab.tracking.hybrid import NativeTracker
from slam_lab.types import Frame


def main() -> None:
    with ExitStack() as stack:
        run(stack)


def run(stack: ExitStack) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline",
        choices=PRESETS,
        help="Named tracking, release and image delivery configuration",
    )
    parser.add_argument(
        "--native-schedule",
        action="store_true",
        help="Dispatch all paced frames with the optional robotics_runtime C++ extension",
    )
    parser.add_argument(
        "--paced",
        action="store_true",
        help="Release frames at source timestamps and record pose deadlines",
    )
    parser.add_argument(
        "--trt-mlp",
        action="store_true",
        help="Execute DA3-Small DINO feed-forward layers with TensorRT",
    )
    parser.add_argument(
        "--async-flow",
        action="store_true",
        help="Keep tracking through pending key updates using chained flow",
    )
    parser.add_argument(
        "--rust-rgb",
        action="store_true",
        help="Decode released images on the scheduler thread and pass through a bounded Rust FIFO",
    )
    parser.add_argument(
        "--trt-graphs",
        action="store_true",
        help="Capture the four-view frontend MLPs during warm-up",
    )
    parser.add_argument(
        "--trt-tune",
        action="store_true",
        help="Build at level 5 for 436 rows (DA3-Small four-view 168px TUM)",
    )
    parser.add_argument("--trt-save", type=Path, help="Save verified local engine to a new file")
    parser.add_argument("--trt-load", type=Path, help="Only load a trusted local TensorRT engine")
    parser.add_argument("--trt-sha256", help="Expected digest of a trusted local engine")
    parser.add_argument("--overlap-keys", action="store_true")
    parser.add_argument("--native-tracker", type=Path)
    parser.add_argument("--local-engine", type=Path, help="Native two-process tracking executable")
    parser.add_argument("--local-policy", choices=["fixed", "adaptive", "bootstrap"])
    parser.add_argument("--local-backend", choices=["resident", "incremental"])
    parser.add_argument("--local-minimum", type=int)
    parser.add_argument("--local-cpu", type=int)
    parser.add_argument("--keyframe-interval", type=int, default=16)
    parser.add_argument("--stride", type=int, default=10, help="Sample every Nth RGB frame")
    parser.add_argument("--batched-graph", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument(
        "--warmup", action="store_true", help="Synthetic two-view reconstruction per model"
    )
    parser.add_argument("--data", type=Path, default=Path("data/tum"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--sequences", nargs="+", choices=TUM_SEQUENCES, default=["freiburg1_xyz", "freiburg1_desk"]
    )
    parser.add_argument("--checkpoint", default="depth-anything/DA3-SMALL")
    parser.add_argument(
        "--revision", help="Immutable Hugging Face revision; recorded after resolution"
    )
    parser.add_argument("--resolution", type=int, default=168)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--async-backend", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-pending-windows", type=int, default=2)
    args = parser.parse_args()
    if any((args.trt_tune, args.trt_save, args.trt_load, args.trt_sha256)) and not args.trt_mlp:
        parser.error("TensorRT engine options require --trt-mlp")
    if (args.trt_load is None) != (args.trt_sha256 is None) or (
        args.trt_load and (args.trt_save or args.trt_tune)
    ):
        parser.error("Load requires a trusted engine and SHA-256 without build options")
    if args.trt_graphs and not (args.trt_mlp and args.warmup):
        parser.error("Graph replay requires --trt-mlp --warmup")
    if args.trt_mlp and args.device != "cuda":
        parser.error("TensorRT requires --device cuda")
    dual = None
    if args.local_engine:
        from slam_lab.mapping.resident import ResidentBackend, incremental
        from slam_lab.tracking.dual import DualPlan

        if any(
            (
                args.pipeline,
                args.native_tracker,
                args.native_schedule,
                args.rust_rgb,
                args.paced,
                args.overlap_keys,
                args.async_flow,
            )
        ):
            parser.error(
                "Local engine owns tracking, ingress and pacing. Choose a single architecture."
            )
        if not args.local_engine.is_file():
            parser.error("Missing local engine")
        try:
            dual = DualPlan(
                args.local_engine,
                args.local_policy or "adaptive",
                args.keyframe_interval,
                min(5, args.keyframe_interval)
                if args.local_minimum is None
                else args.local_minimum,
                -1 if args.local_cpu is None else args.local_cpu,
                incremental if args.local_backend == "incremental" else ResidentBackend,
            )
        except ValueError as error:
            parser.error(str(error))
    elif any(
        x is not None
        for x in (args.local_policy, args.local_backend, args.local_minimum, args.local_cpu)
    ):
        parser.error("Local options require --local-engine")
    tracker = NativeTracker(args.native_tracker) if args.native_tracker else None
    if args.keyframe_interval < 2:
        parser.error("keyframe interval must be at least two")
    try:
        legacy = dict(
            paced=args.paced,
            native_schedule=args.native_schedule,
            overlap_keys=args.overlap_keys,
            async_flow=args.async_flow,
            rust_rgb=args.rust_rgb,
        )
        if args.pipeline:
            if any(legacy.values()):
                parser.error(
                    "Choose either --pipeline or legacy tracking, release and ingress flags"
                )
            plan = PRESETS[args.pipeline].build(tracker, args.keyframe_interval)
        else:
            plan = resolve(None, tracker, args.keyframe_interval, **legacy)
    except ValueError as error:
        parser.error(str(error))
    if args.stride < 1:
        parser.error("stride must be positive")
    if args.max_pending_windows < 1:
        parser.error("max-pending-windows must be positive")
    if args.output.exists():
        parser.error("Choose a new output directory; benchmark results are never overwritten")
    if args.threads < 1 or args.resolution < 56:
        parser.error("threads must be positive and resolution >=56")
    if args.max_frames is not None and args.max_frames < 3:
        parser.error("Need at least three sampled frames")
    gpu, sampler = stack.enter_context(cuda_monitor()) if args.device == "cuda" else (None, None)
    args.data.mkdir(parents=True, exist_ok=True)
    for name in args.sequences:
        directory = args.data / f"rgbd_dataset_{name}"
        if directory.exists():
            continue
        if not args.download:
            parser.error(f"Missing {directory}; use --download or provide extracted TUM data")
        archive = args.data / f"{name}.tgz"
        if not archive.exists():
            partial = archive.with_suffix(".partial")
            with urllib.request.urlopen(TUM_SEQUENCES[name]["url"], timeout=60) as source:
                with partial.open("wb") as target:
                    shutil.copyfileobj(source, target)
            partial.replace(archive)
        if sha256_file(archive) != TUM_SEQUENCES[name]["sha256"]:
            raise ValueError(f"Dataset archive checksum mismatch: {archive}")
        with tarfile.open(archive) as source:
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(dir=args.data) as staging:
                source.extractall(staging, filter="data")
                (Path(staging) / directory.name).rename(directory)
    import torch
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits

    from slam_lab.adapters import DA3Model
    from slam_lab.backend import SlamConfig

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_dir():
        checkpoint = Path(
            snapshot_download(
                args.checkpoint,
                revision=args.revision,
                allow_patterns=["config.json", "model.safetensors"],
            )
        )
    metadata = environment_metadata()
    metadata.update(
        device=args.device,
        seed=0,
        checkpoint=args.checkpoint,
        checkpoint_revision=args.revision or checkpoint.name,
        checkpoint_hashes={
            name: sha256_file(checkpoint / name) for name in ["config.json", "model.safetensors"]
        },
        resolution=args.resolution,
        command=sys.argv,
        sources={
            str(path): sha256_file(path) for path in sorted(Path("src/slam_lab").rglob("*.py"))
        },
    )
    if args.native_tracker:
        metadata["tracker_sha256"] = sha256_file(args.native_tracker)
    if gpu is not None:
        metadata["gpu"] = gpu
    if (
        args.revision == "e08cab65ca0ec38e7826075418411ab90cab4da3"
        and metadata["checkpoint_hashes"]["model.safetensors"]
        != "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf"
    ):
        raise ValueError("DA3-Small checkpoint digest mismatch")
    started = time.perf_counter()
    frontend = DA3Model(str(checkpoint), args.device, args.resolution)
    backend = DA3Model(str(checkpoint), args.device, args.resolution)
    if gpu is not None:
        torch.cuda.synchronize()
    metadata["model_load_s"] = time.perf_counter() - started
    if args.trt_mlp:
        from slam_lab.learning.trt_mlp import install

        started = time.perf_counter()
        metadata["tensorrt"] = install(
            [frontend.model, backend.model],
            tune=args.trt_tune,
            save=args.trt_save,
            load=args.trt_load,
            digest=args.trt_sha256,
        )
        metadata["tensorrt"]["build_and_verify_s"] = time.perf_counter() - started
    if args.warmup:
        image = np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        frames = [Frame(i, i / 30, np.roll(image, i * 4, axis=1)) for i in range(2)]
        started = time.perf_counter()
        for model in (frontend, backend):
            model.reconstruct(frames)
        if dual and dual.policy == "bootstrap":
            # Match both the initial view count and TUM sensor dimensions.
            first = np.random.default_rng(2).integers(0, 256, (480, 640, 3), dtype=np.uint8)
            frontend.reconstruct([Frame(0, 0.0, first)])
        if gpu is not None:
            torch.cuda.synchronize()
        metadata["warmup_s"] = time.perf_counter() - started
    if args.trt_graphs:
        from slam_lab.learning.trt_mlp import arm_graphs, graph_stats

        started = time.perf_counter()
        arm_graphs(frontend.model)
        probe = np.random.default_rng(1).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        frontend.reconstruct([Frame(i, i / 30, np.roll(probe, i * 4, axis=1)) for i in range(4)])
        torch.cuda.synchronize()
        metadata["tensorrt"]["graphs"] = graph_stats(frontend.model)
        metadata["tensorrt"]["capture_and_verify_s"] = time.perf_counter() - started
    config = SlamConfig(window=12, stride=3, batched_graph=args.batched_graph)
    args.output.mkdir(parents=True)
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2))
    results = []
    with threadpool_limits(limits=args.threads):
        for name in args.sequences:
            directory = args.data / f"rgbd_dataset_{name}"
            if dual is not None:
                from slam_lab.tracking.dual import run_dual_sequence

                results.append(
                    run_dual_sequence(
                        directory,
                        args.output / directory.name,
                        frontend,
                        backend,
                        config,
                        plan=dual,
                        stride=args.stride,
                        max_frames=args.max_frames,
                        gpu=sampler,
                        asynchronous=args.async_backend,
                        max_pending_windows=args.max_pending_windows,
                    )
                )
                continue
            results.append(
                run_tum_sequence(
                    directory,
                    args.output / directory.name,
                    frontend,
                    backend,
                    config,
                    max_frames=args.max_frames,
                    gpu=sampler,
                    pipeline=plan,
                    stride=args.stride,
                    asynchronous=args.async_backend,
                    max_pending_windows=args.max_pending_windows,
                )
            )
    if args.trt_graphs:
        from slam_lab.learning.trt_mlp import graph_stats

        metadata["tensorrt"]["graphs"] = graph_stats(frontend.model)
    write_report(args.output, results, metadata)
    print(f"Report: {args.output / 'README.md'}")


if __name__ == "__main__":
    main()
