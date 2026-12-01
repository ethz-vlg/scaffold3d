#!/bin/bash
# Add real-SfM payloads to the existing H15 3M FF/GT payload scenes.
# This stage reuses ff_outputs.bin from stage 4 and runs in two phases:
# 1. GPU-heavy RoMa matching writes sparse sfm_match_bundle.bin sidecars.
# 2. CPU-heavy BA/DLT consumes those bundles and writes sfm_dlt_outputs.bin.
# It keeps ba_config.shared_camera=false so the exported calibrated intrinsics
# remain per-view.
# Usage:
#   sbatch scripts/slurm/H/H15/precompute_epoch_h15_3m_6_build_sfm_payloads.sh
#   sbatch --array=0 scripts/slurm/H/H15/precompute_epoch_h15_3m_6_build_sfm_payloads.sh
#SBATCH --job-name=precompute_h15_3m_sfm_payloads
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --partition=normal
#SBATCH --account=a0129
#SBATCH --time=00:30:00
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
NGPU="${SLURM_GPUS_ON_NODE:-4}"
MATCH_WORKERS=12
SFM_CPU_WORKERS=196
SFM_CPU_OMP_THREADS=2

if [[ ! -d "${EXTRACTED_SHARD_ROOT}" ]]; then
  echo "Missing extracted shard root: ${EXTRACTED_SHARD_ROOT}" >&2
  exit 1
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

    pids=()
    for rank in $(seq 0 $(( "'"${MATCH_WORKERS}"'" - 1 ))); do
      device=$(( rank % "'"${NGPU}"'" ))
      (
        GGPT_EXPORT_WORKER_RANK="${rank}" \
        GGPT_EXPORT_WORKER_WORLD_SIZE="'"${MATCH_WORKERS}"'" \
        GGPT_EXPORT_WORKER_DEVICE="${device}" \
        CUDA_VISIBLE_DEVICES=$(seq -s, 0 $(( "'"${NGPU}"'" - 1 ))) \
        python -m sfm.export_match_payloads \
          --config-name benchmark_sfm_train_scene_root \
          data_root="'"${EXTRACTED_SHARD_ROOT}"'" \
          output_root="'"${PAYLOAD_SHARD_ROOT}"'" \
          dataset_name=h15_3m_gtgeo \
          common_config.ddp=false \
          common_config.num_workers=4 \
          common_config.save_vis=false \
          common_config.save_outputs=true \
          common_config.run_sfm=true \
          match_config.save_vis=false \
          ba_config.calibrated=true \
          ba_config.refine_focal_length=false \
          ba_config.shared_camera=false
      ) &
      pids+=($!)
    done

    rc=0
    for pid in "${pids[@]}"; do
      if ! wait "${pid}"; then
        rc=1
      fi
    done
    if [[ "${rc}" -ne 0 ]]; then
      exit "${rc}"
    fi

    pids=()
    for rank in $(seq 0 $(( "'"${SFM_CPU_WORKERS}"'" - 1 ))); do
      (
        GGPT_EXPORT_WORKER_RANK="${rank}" \
        GGPT_EXPORT_WORKER_WORLD_SIZE="'"${SFM_CPU_WORKERS}"'" \
        GGPT_SFM_FROM_MATCH_DEVICE=cpu \
        OMP_NUM_THREADS="'"${SFM_CPU_OMP_THREADS}"'" \
        MKL_NUM_THREADS="'"${SFM_CPU_OMP_THREADS}"'" \
        OPENBLAS_NUM_THREADS="'"${SFM_CPU_OMP_THREADS}"'" \
        NUMEXPR_NUM_THREADS="'"${SFM_CPU_OMP_THREADS}"'" \
        python -m sfm.export_sfm_from_match_payloads \
          --config-name benchmark_sfm_train_scene_root \
          output_root="'"${PAYLOAD_SHARD_ROOT}"'" \
          dataset_name=h15_3m_gtgeo \
          common_config.ddp=false \
          common_config.save_vis=false \
          common_config.save_outputs=true \
          common_config.run_sfm=true \
          match_config.save_vis=false \
          ba_config.calibrated=true \
          ba_config.refine_focal_length=false \
          ba_config.shared_camera=false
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
