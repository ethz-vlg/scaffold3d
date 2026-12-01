#!/bin/bash
# Build or refresh the version-2 scene-shape manifest for the H15 3M payload-backed root.
# This manifest records whether each payload scene already has sfm_dlt_outputs.bin, so
# rerun it after stage 6 if you want the same root to support real-SfM training.
# Usage:
#   sbatch scripts/slurm/H/H15/precompute_epoch_h15_3m_7_build_scene_shape_manifest.sh
#SBATCH --job-name=precompute_h15_3m_scene_manifest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128000
#SBATCH --partition=normal
#SBATCH --account=a0129
#SBATCH --time=06:00:00
#SBATCH --output=./logs/slurm_logs/%x-%j.out
#SBATCH --error=./logs/slurm_logs/%x-%j.out
#SBATCH --chdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker

set -euo pipefail
set -x

PAYLOAD_ROOT_BASE="/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/h15_3m_ffgt_payloads"
EXTRACTED_ROOT_BASE="/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/h15_3m_extracted"
SCENE_ROOT="/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/h15_3m_gtgeo"
DATASET_NAME="h15_3m_gtgeo"
OUTPUT_WIDTH=518
NUM_WORKERS=64

srun \
  --cpu-bind=none \
  --environment=nane \
  --ntasks=1 \
  --cpus-per-task="${SLURM_CPUS_PER_TASK:-64}" \
  --container-workdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker \
  env \
    PAYLOAD_ROOT_BASE="${PAYLOAD_ROOT_BASE}" \
    EXTRACTED_ROOT_BASE="${EXTRACTED_ROOT_BASE}" \
    SCENE_ROOT="${SCENE_ROOT}" \
    DATASET_NAME="${DATASET_NAME}" \
    OUTPUT_WIDTH="${OUTPUT_WIDTH}" \
    NUM_WORKERS="${NUM_WORKERS}" \
  bash -lc '
    source /users/fraji/venvs/nane/bin/activate
    set -euo pipefail
    exec python scripts/ggpt/build_payload_scene_shape_manifest.py \
      --payload-root-base "${PAYLOAD_ROOT_BASE}" \
      --extracted-root-base "${EXTRACTED_ROOT_BASE}" \
      --scene-root "${SCENE_ROOT}" \
      --dataset-name "${DATASET_NAME}" \
      --output-width "${OUTPUT_WIDTH}" \
      --num-workers "${NUM_WORKERS}" \
      --overwrite
  '
