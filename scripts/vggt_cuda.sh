#!/usr/bin/env bash
# Launched in a fresh checkout by slam_lab.remote on a Linux CUDA host.
set -euo pipefail
out=${1:?artifact directory}
cache=${2:?cache directory}
sequence=${3:?TUM sequence}
mode=${4:?smoke or defaults}
shift 4
uv sync --locked --extra benchmark --extra gpu
uv pip list --format json > "$out/packages.json"
export SLAM_VGGT_SEED=0 MPLBACKEND=Agg TORCH_HOME="$PWD/../torch"
hub="$TORCH_HOME/hub"
mkdir -p "$hub/checkpoints" "$cache/weights"
fetch() {
  git init -q "$1"
  git -C "$1" fetch -q --depth=1 "https://github.com/$2.git" "$3"
  git -C "$1" checkout -q --detach FETCH_HEAD
  test "$(git -C "$1" rev-parse HEAD)" = "$3"
  echo "$2 $3" >> "$out/revisions.txt"
}
asset() {
  echo "Staging $1"
  local dest="$cache/weights/$1"
  if ! test -f "$dest"; then
    curl --retry 3 --fail --silent --show-error --location "$2" -o "$dest.partial"
    echo "$3  $dest.partial" | sha256sum -c -
    mv "$dest.partial" "$dest"
  fi
  echo "$3  $dest" | sha256sum -c -
  echo "$3  $1" >> "$out/weights.sha256"
  ln -s "$dest" "$hub/checkpoints/$1"
}
rev=35327ac28b7d193df9ccc39ba6346052bb6f1207
fetch ../solver MIT-SPARK/VGGT-SLAM "$rev"
fetch ../spark MIT-SPARK/VGGT_SPARK 13b2c09d36e2d47b7d61f37dd0d61252e6b80aae
fetch ../salad Dominic101/salad 33ca9c0ca1e10cbb21efc0d6a5fcb6d45688e42d
fetch "$hub/facebookresearch_dinov2_main" facebookresearch/dinov2 7764ea0f912e53c92e82eb78a2a1631e92725fc8
ln -s "$hub/facebookresearch_dinov2_main" "$hub/facebookresearch_dinov2_master"
asset dino_salad.ckpt https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt 6b3f1720954293e83da6966c5cfcfc6713200d7fefadcca76fc51aeb80b3cada
asset dinov2_vitb14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth 0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73
asset model.pt https://huggingface.co/facebook/VGGT-1B/resolve/860abec7937da0a4c03c41d3c269c366e82abdf9/model.pt d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0
uv venv --python 3.11 ../cuda
py="$PWD/../cuda/bin/python"
uv pip install --python "$py" torch==2.3.1 torchvision==0.18.1 numpy==1.26.4 open3d==0.19.0 'opencv-python-headless<4.12' 'huggingface-hub<1' einops safetensors pytorch-metric-learning pytorch-lightning==2.4.0 torchmetrics==1.5.2 termcolor viser==0.2.23 tqdm omegaconf scipy requests trimesh matplotlib lz4 gtsam-develop==4.3.2.dev202612131501 ftfy regex 'setuptools<81'
uv pip freeze --python "$py" > "$out/solver-freeze.txt"
export PYTHONPATH="$PWD/../spark:$PWD/../salad"
"$py" -c 'import torch,gtsam; print(torch.cuda.get_device_name(),torch.version.cuda,gtsam.SL4);assert torch.cuda.is_bf16_supported()'
echo "Synthetic VGGT and SALAD smoke"
"$py" - <<'SMOKE'
import torch
from salad.eval import load_model
from vggt.models.vggt import VGGT
from pathlib import Path
torch.manual_seed(0)
w=Path(torch.hub.get_dir())/"checkpoints"
retriever=load_model(str(w/"dino_salad.ckpt"))
model=VGGT()
model.load_state_dict(torch.load(w/"model.pt",map_location="cpu",weights_only=True))
model.eval().bfloat16().cuda()
with torch.no_grad():
    image=torch.rand(1,3,224,224,device="cuda")
    pair=torch.cat([image,image.roll(4,3)])
    desc=retriever(pair)
    pred=model(pair)
    assert desc.shape[0]==2 and torch.isfinite(desc).all()
    assert torch.isfinite(pred["pose_enc"]).all() and torch.isfinite(pred["depth"]).all()
    print("CUDA smoke passed",desc.shape,pred["pose_enc"].shape)
SMOKE
echo "Preparing $sequence"
.venv/bin/python - "$cache/tum" "$sequence" <<'DATA'
import shutil, sys, tarfile, tempfile, urllib.request
from pathlib import Path
from slam_lab.benchmark import TUM_SEQUENCES, sha256_file

root, name = Path(sys.argv[1]), sys.argv[2]
spec = TUM_SEQUENCES[name]
root.mkdir(parents=True,exist_ok=True)
archive = root / f"{name}.tgz"
if not archive.is_file():
    with urllib.request.urlopen(spec["url"],timeout=120) as response, archive.with_suffix(".partial").open("wb") as f:
        shutil.copyfileobj(response,f)
    if sha256_file(archive.with_suffix(".partial")) != spec["sha256"]:
        raise ValueError("TUM download digest mismatch")
    archive.with_suffix(".partial").replace(archive)
if sha256_file(archive) != spec["sha256"]:
    raise ValueError("TUM digest mismatch")
with tempfile.TemporaryDirectory(dir=root) as stage, tarfile.open(archive) as f:
    f.extractall(stage,filter="data")
    Path(stage,f"rgbd_dataset_{name}").rename(Path.cwd().parent/f"rgbd_dataset_{name}")
DATA
run_trial() {
  label=$1
  size=$2
  disparity=$3
  shift 3
  echo "Starting $label with seed $SLAM_VGGT_SEED"
  folder="$out/$label/rgbd_dataset_$sequence"
  echo "{\"checkout\":\"$PWD/../solver\",\"python\":\"$py\",\"submap_size\":$size,\"min_disparity\":$disparity,\"max_loops\":1,\"png_compression\":0,\"execution_mode\":\"offline-subprocess\"}" > "$out/$label.json"
  echo '{"seed":0,"device":"cuda","retrieval":"DINOv2 SALAD"}' > "$out/solver.json"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,nounits -lms 100 > "$out/$label-gpu.csv" &
  monitor=$!
  status=0
  .venv/bin/python -m slam_lab.experiment_cli --factory slam_lab.bridges.vggt_approach:create --approach vggt-slam-2 --revision "$rev" --config "$out/$label.json" --environment "$out/solver.json" --data "$PWD/../rgbd_dataset_$sequence" --output "$folder" "$@" || status=$?
  kill "$monitor" || true
  wait "$monitor" || true
  for f in upstream.log poses.txt; do
    if test -f "$folder/runtime/$f"; then cp "$folder/runtime/$f" "$folder"; fi
  done
  if test "$status" -ne 0; then tail -35 "$folder/upstream.log"; return "$status"; fi
}
case "$mode" in
  smoke) run_trial replay 2 0 "$@" ;;
  defaults) run_trial replay 16 50 "$@" ;;
  *) exit 2 ;;
esac
