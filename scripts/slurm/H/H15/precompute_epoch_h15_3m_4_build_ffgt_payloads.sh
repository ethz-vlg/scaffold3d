#!/bin/bash
# Build H15 3M GGPT training payloads without running GGPTSfM.
# Writes gt.bin, ff_outputs.bin, vggt_cnn_features.bin, and vggt_dpt_tokens.bin.
# Intentionally does not write sfm_dlt_outputs.bin; H15 GT-SfM training uses force_gt_geo_input=true.
# Usage:
#   sbatch scripts/slurm/H/H15/precompute_epoch_h15_3m_4_build_ffgt_payloads.sh
#SBATCH --job-name=precompute_h15_3m_ffgt_payloads
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --partition=normal
#SBATCH --account=a0129
#SBATCH --time=00:10:00
#SBATCH --output=./logs/slurm_logs/%x-%j_%a.out
#SBATCH --error=./logs/slurm_logs/%x-%j_%a.out
#SBATCH --array=0-499%64
#SBATCH --chdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker

set -euo pipefail
set -x

SHARD_ID="${SLURM_ARRAY_TASK_ID}"
SHARD_NAME="$(printf 'shard_%05d' "${SHARD_ID}")"
EXTRACTED_ROOT_BASE="/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/h15_3m_extracted"
PAYLOAD_ROOT_BASE="/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/h15_3m_ffgt_payloads"
EXTRACTED_SHARD_ROOT="${EXTRACTED_ROOT_BASE}/${SHARD_NAME}"
PAYLOAD_SHARD_ROOT="${PAYLOAD_ROOT_BASE}/${SHARD_NAME}"
DATASET_NAME="h15_3m_gtgeo"
NGPU="${SLURM_GPUS_ON_NODE:-4}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-4}"
TOTAL_WORKERS="$(( NGPU * WORKERS_PER_GPU ))"
DATA_WORKERS_PER_PROCESS="${DATA_WORKERS_PER_PROCESS:-4}"

if [[ ! -d "${EXTRACTED_SHARD_ROOT}" ]]; then
  echo "Missing extracted shard root: ${EXTRACTED_SHARD_ROOT}" >&2
  exit 1
fi

set +e
python3 - <<PY
from pathlib import Path
import sys

extracted_shard_root = Path("${EXTRACTED_SHARD_ROOT}")
payload_shard_root = Path("${PAYLOAD_SHARD_ROOT}")
dataset_name = "${DATASET_NAME}"

extracted_scenes = sorted(p.name for p in extracted_shard_root.iterdir() if p.is_dir())
save_root = payload_shard_root / "save" / dataset_name
required = (
    "gt.bin",
    "ff_outputs.bin",
    "vggt_cnn_features.bin",
    "vggt_dpt_tokens.bin",
)

if save_root.is_dir():
    payload_scenes = sorted(p.name for p in save_root.iterdir() if p.is_dir())
    complete = (
        payload_scenes == extracted_scenes
        and all(all((save_root / scene / name).is_file() for name in required) for scene in payload_scenes)
    )
    if complete:
        print(f"FF/GT payload shard already complete: {payload_shard_root}")
        sys.exit(3)

    print(f"FF/GT payload shard is incomplete; preserving existing non-FF/GT payloads and refilling: {payload_shard_root}")
PY
preflight_rc=$?
set -e
if [[ "${preflight_rc}" -eq 3 ]]; then
  exit 0
fi
if [[ "${preflight_rc}" -ne 0 ]]; then
  exit "${preflight_rc}"
fi

srun \
  --cpu-bind=none \
  --environment=nane \
  --ntasks=1 \
  --cpus-per-task="${SLURM_CPUS_PER_TASK:-288}" \
  --container-workdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker/third_party/GGPT \
  env \
    HYDRA_FULL_ERROR=1 \
    NGPU="${NGPU}" \
  bash -lc '
    source /users/fraji/venvs/nane/bin/activate
    set -euo pipefail
    mkdir -p "'"${PAYLOAD_SHARD_ROOT}"'"
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    pids=()
    for rank in $(seq 0 $(( "'"${TOTAL_WORKERS}"'" - 1 ))); do
      device=$(( rank % "'"${NGPU}"'" ))
      (
        GGPT_EXPORT_WORKER_RANK="${rank}" \
        GGPT_EXPORT_WORKER_WORLD_SIZE="'"${TOTAL_WORKERS}"'" \
        GGPT_EXPORT_WORKER_DEVICE="${device}" \
        CUDA_VISIBLE_DEVICES=$(seq -s, 0 $(( "'"${NGPU}"'" - 1 ))) \
        python -m sfm.export_ffgt_payloads \
          --config-name benchmark_sfm_train_scene_root \
          data_root="'"${EXTRACTED_SHARD_ROOT}"'" \
          output_root="'"${PAYLOAD_SHARD_ROOT}"'" \
          dataset_name="'"${DATASET_NAME}"'" \
          common_config.ddp=false \
          common_config.num_workers="'"${DATA_WORKERS_PER_PROCESS}"'" \
          common_config.run_sfm=false \
          common_config.save_vis=false \
          match_config.models=[]
      ) &
      pids+=($!)
    done

    rc=0
    for pid in "${pids[@]}"; do
      if ! wait "${pid}"; then
        rc=1
      fi
    done
    exit "${rc}"
  '
