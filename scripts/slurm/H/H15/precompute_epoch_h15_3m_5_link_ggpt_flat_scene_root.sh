#!/bin/bash
# Link H15 3M FF/GT payload scenes into one flat train root.
# The linked root intentionally does not require sfm_dlt_outputs.bin.
# Usage:
#   sbatch scripts/slurm/H/H15/precompute_epoch_h15_3m_5_link_ggpt_flat_scene_root.sh
#SBATCH --job-name=precompute_h15_3m_link_root
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64000
#SBATCH --partition=normal
#SBATCH --account=a0129
#SBATCH --time=02:00:00
#SBATCH --output=./logs/slurm_logs/%x-%j.out
#SBATCH --error=./logs/slurm_logs/%x-%j.out
#SBATCH --chdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker

set -euo pipefail
set -x

PAYLOAD_ROOT_BASE="/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/h15_3m_ffgt_payloads"
DATASET_NAME="h15_3m_gtgeo"
FLAT_SCENE_ROOT="/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/h15_3m_gtgeo"

srun \
  --cpu-bind=none \
  --environment=nane \
  --ntasks=1 \
  --cpus-per-task="${SLURM_CPUS_PER_TASK:-32}" \
  --container-workdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker \
  env \
    PAYLOAD_ROOT_BASE="${PAYLOAD_ROOT_BASE}" \
    DATASET_NAME="${DATASET_NAME}" \
    FLAT_SCENE_ROOT="${FLAT_SCENE_ROOT}" \
  bash -lc '
    source /users/fraji/venvs/nane/bin/activate
    set -euo pipefail
    python - <<PY
from pathlib import Path
import os
import shutil

payload_root_base = Path(os.environ["PAYLOAD_ROOT_BASE"])
dataset_name = os.environ["DATASET_NAME"]
dst_root = Path(os.environ["FLAT_SCENE_ROOT"])

if dst_root.exists():
    shutil.rmtree(dst_root)
dst_root.mkdir(parents=True, exist_ok=True)

linked = 0
skipped_incomplete = 0
required = (
    "gt.bin",
    "ff_outputs.bin",
    "vggt_cnn_features.bin",
    "vggt_dpt_tokens.bin",
)
for src in sorted(payload_root_base.glob("shard_*/save/" + dataset_name + "/*")):
    if not src.is_dir():
        continue
    if not all((src / name).is_file() for name in required):
        skipped_incomplete += 1
        continue
    dst = dst_root / src.name
    if dst.exists():
        if os.path.realpath(dst) != str(src.resolve()):
            raise RuntimeError(f"duplicate scene link target for {src.name}: {dst} vs {src}")
        continue
    os.symlink(src.resolve(), dst)
    linked += 1

print(f"linked {linked} complete scenes into {dst_root}")
print(f"skipped {skipped_incomplete} incomplete scenes")
PY
  '
