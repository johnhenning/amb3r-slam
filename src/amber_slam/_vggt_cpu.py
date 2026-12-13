"""Optional CPU replay of the pinned solver with retrieval disabled."""

import argparse
import hashlib
import importlib
import os
import sys
from pathlib import Path
from typing import Any


def solver_namespace() -> dict[str, Any]:
    """Adapt the exact audited source in the child only, leaving the checkout intact."""
    path = Path("vggt_slam/solver.py")
    source = path.read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "29e5034b03bd717c95eada7fbe645a46fa968eadb5384eaebea137a5b14cd712"
    ):
        raise ValueError("Unsupported solver source")
    lines = source.decode().splitlines()
    # Drop SALAD and viewer imports and construction, the unused CUDA dtype
    # query and the unconditional descriptor extraction. Keep line numbering.
    for number in (16, 22, 48, 54, 309, 323):
        lines[number - 1] = ""
    lines[342] = "            detected_loops = []"
    namespace: dict[str, Any] = {"__file__": str(path), "__name__": "cpu_solver"}
    exec(compile("\n".join(lines), str(path), "exec"), namespace)
    return namespace


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--spark", required=True)
    parser.add_argument("--image_folder", type=Path, required=True)
    parser.add_argument("--log_path", required=True)
    parser.add_argument("--submap_size", type=int, required=True)
    parser.add_argument("--min_disparity", type=float, required=True)
    parser.add_argument("--max_loops", choices=["0"], required=True)
    parser.add_argument("--log_results", action="store_true", required=True)
    parser.add_argument("--skip_dense_log", action="store_true", required=True)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [args.spark, str(Path.cwd())]
    torch = importlib.import_module("torch")
    cv2 = importlib.import_module("cv2")
    cv2.setNumThreads(1)
    solver = solver_namespace()["Solver"](init_conf_threshold=25.0, lc_thres=0.95)
    model_class = importlib.import_module("vggt.models.vggt").VGGT
    # Instantiate in BF16 to avoid materializing another 5 GB FP32 copy.
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = model_class()
    finally:
        torch.set_default_dtype(dtype)
    model.to(torch.bfloat16).eval()
    model.load_state_dict(
        importlib.import_module("safetensors.torch").load_file(args.checkpoint), strict=True
    )
    paths = sorted(args.image_folder.glob("*.png"))
    group: list[str] = []
    for path in paths:
        if solver.flow_tracker.compute_disparity(cv2.imread(str(path)), args.min_disparity):
            group.append(str(path))
        if len(group) == args.submap_size + 1 or (path == paths[-1] and len(group) >= 2):
            predictions = solver.run_predictions(group, model, 0, None, None)
            solver.add_points(predictions)
            solver.graph.optimize()
            group = group[-1:]
            del predictions
    if not solver.map.get_num_submaps():
        raise ValueError("Insufficient keyframes")
    print("Total number of submaps in map", solver.map.get_num_submaps())
    print("Total number of loop closures in map", solver.graph.get_num_loops())
    solver.map.write_poses_to_file(args.log_path, solver.graph, kitti_format=False)


if __name__ == "__main__":
    main()
