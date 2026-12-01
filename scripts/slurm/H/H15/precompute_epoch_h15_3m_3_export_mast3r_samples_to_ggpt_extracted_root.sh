#!/bin/bash
# Export H15 3M precomputed samples into GGPT's extracted scene layout.
# This writes images/depths/intrinsics/extrinsics only; payload binaries are built in stage 4.
# Usage:
#   sbatch scripts/slurm/H/H15/precompute_epoch_h15_3m_3_export_mast3r_samples_to_ggpt_extracted_root.sh
#SBATCH --job-name=precompute_h15_3m_export_extracted
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --mem=192000
#SBATCH --partition=normal
#SBATCH --account=a0129
#SBATCH --time=12:00:00
#SBATCH --output=./logs/slurm_logs/%x-%j.out
#SBATCH --error=./logs/slurm_logs/%x-%j.out
#SBATCH --chdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker

set -euo pipefail
set -x

MANIFEST_ROOT="/capstor/scratch/cscs/fraji/datasets/mast3r_preprocessed_data/precomputed/train_epoch00_h15_3m"
SHARDS_DIR="${MANIFEST_ROOT}/shards"
EXTRACTED_ROOT_BASE="/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/h15_3m_extracted"
EXPORT_PARALLELISM=72
EXPORT_THREAD_LIMIT=4

srun \
  --cpu-bind=none \
  --environment=nane \
  --ntasks=1 \
  --cpus-per-task="${SLURM_CPUS_PER_TASK:-288}" \
  --container-workdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker \
  env \
    MANIFEST_ROOT="${MANIFEST_ROOT}" \
    SHARDS_DIR="${SHARDS_DIR}" \
    EXTRACTED_ROOT_BASE="${EXTRACTED_ROOT_BASE}" \
    EXPORT_PARALLELISM="${EXPORT_PARALLELISM}" \
    EXPORT_THREAD_LIMIT="${EXPORT_THREAD_LIMIT}" \
  bash -lc '
    source /users/fraji/venvs/nane/bin/activate
    set -euo pipefail
    export OMP_NUM_THREADS="${EXPORT_THREAD_LIMIT}"
    export MKL_NUM_THREADS="${EXPORT_THREAD_LIMIT}"
    export OPENBLAS_NUM_THREADS="${EXPORT_THREAD_LIMIT}"
    export NUMEXPR_NUM_THREADS="${EXPORT_THREAD_LIMIT}"

    mkdir -p "${EXTRACTED_ROOT_BASE}"

    run_one() {
      shard_json="$1"
      shard_name="$(basename "${shard_json}" .jsonl)"
      python scripts/ggpt/export_precomputed_to_extracted.py \
        --in_root "${MANIFEST_ROOT}" \
        --index "${shard_json}" \
        --out_root "${EXTRACTED_ROOT_BASE}/${shard_name}" \
        --sample_path_base in_root \
        --skip_existing
    }
    export -f run_one
    export MANIFEST_ROOT EXTRACTED_ROOT_BASE

    find "${SHARDS_DIR}" -maxdepth 1 -name "shard_*.jsonl" | sort | \
      xargs -n1 -P"${EXPORT_PARALLELISM}" bash -lc '"'"'run_one "$1"'"'"' _
  '
