#!/bin/bash
# Merge H15 3M manifest parts and split into payload/export shards.
# Usage:
#   sbatch scripts/slurm/H/H15/precompute_epoch_h15_3m_2_manifest_merge.sh
#SBATCH --job-name=precompute_h15_3m_manifest_merge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128000
#SBATCH --partition=normal
#SBATCH --account=a0129
#SBATCH --time=02:00:00
#SBATCH --output=./logs/slurm_logs/%x-%j.out
#SBATCH --error=./logs/slurm_logs/%x-%j.out
#SBATCH --chdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker

set -euo pipefail
set -x

MANIFEST_ROOT="/capstor/scratch/cscs/fraji/datasets/mast3r_preprocessed_data/precomputed/train_epoch00_h15_3m"
REQUIRE_PARTS=200
NUM_SHARDS=500

srun \
  --cpu-bind=none \
  --environment=nane \
  --ntasks=1 \
  --cpus-per-task="${SLURM_CPUS_PER_TASK:-32}" \
  --container-workdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker \
  env \
    MANIFEST_ROOT="${MANIFEST_ROOT}" \
    REQUIRE_PARTS="${REQUIRE_PARTS}" \
    NUM_SHARDS="${NUM_SHARDS}" \
  bash -lc '
    source /users/fraji/venvs/nane/bin/activate
    set -euo pipefail
    shopt -s nullglob
    part_indices=("${MANIFEST_ROOT}"/index.part*.jsonl)
    if (( ${#part_indices[@]} > 0 )); then
      python -m scripts.precompute.merge_manifest_parts \
        --manifest_dir "${MANIFEST_ROOT}" \
        --require_parts "${REQUIRE_PARTS}"
    elif [[ -f "${MANIFEST_ROOT}/index.jsonl" ]]; then
      echo "No index.part*.jsonl files found; reusing existing merged index.jsonl and only rebuilding shards."
    else
      echo "Missing both index.part*.jsonl files and merged index.jsonl under ${MANIFEST_ROOT}" >&2
      exit 1
    fi
    python -m scripts.precompute.split_manifest \
      --manifest_dir "${MANIFEST_ROOT}" \
      --num_shards "${NUM_SHARDS}"
  '
