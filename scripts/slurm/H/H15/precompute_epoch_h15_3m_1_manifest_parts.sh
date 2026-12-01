#!/bin/bash
# Build the H15 3M raw-sample manifest parts from the H10OWG dataset mix.
# This is manifest-only; it does not run feedforward, GGPTSfM, or payload export.
# Usage:
#   sbatch scripts/slurm/H/H15/precompute_epoch_h15_3m_1_manifest_parts.sh
#SBATCH --job-name=precompute_h15_3m_manifest_parts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --mem=460000
#SBATCH --partition=normal
#SBATCH --account=a0129
#SBATCH --time=00:45:00
#SBATCH --output=./logs/slurm_logs/%x-%j_%a.out
#SBATCH --error=./logs/slurm_logs/%x-%j_%a.out
#SBATCH --array=0-199%25
#SBATCH --chdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker

set -euo pipefail
set -x

join_by_plus() {
  local out=""
  local part=""
  for part in "$@"; do
    if [[ -z "${out}" ]]; then
      out="${part}"
    else
      out="${out} + ${part}"
    fi
  done
  echo "${out}"
}

OUT_BASE="/capstor/scratch/cscs/fraji/datasets/mast3r_preprocessed_data/precomputed"
TRAIN_OUT_ROOT="${OUT_BASE}/train_epoch00_h15_3m"
SEED=720
BATCH_SIZE=32
NUM_WORKERS=48
BATCH_WORKERS=24
MAX_SAMPLES=0
PARTS=200
PART_ID="${SLURM_ARRAY_TASK_ID}"
ID_OFFSET=0
INDEX_NAME="$(printf 'index.part%03d.jsonl' "${PART_ID}")"
META_NAME="$(printf 'index_meta.part%03d.json' "${PART_ID}")"
TRAIN_NUM_VIEWS="[2,3,4,5,6]"
HABITAT_NUM_VIEWS="[3,4,5]"
TRAIN_RESOLUTIONS="[(512, 384), (512, 336), (512, 288), (512, 240), (512, 160)]"

if [[ "${PART_ID}" -ge "${PARTS}" ]]; then
  echo "Invalid PART_ID=${PART_ID} for PARTS=${PARTS}" >&2
  exit 2
fi

ROOT="datasets/mast3r_preprocessed_data/"
OWG_ROOT="/iopsstor/scratch/cscs/fraji/datasets/mast3r_preprocessed_data/omniworld_game_full_mf32_zfar72"
ARGS1="resolution=${TRAIN_RESOLUTIONS}, num_views=${TRAIN_NUM_VIEWS}, n_corres=8192, nneg=0.5,"
ARGS1_HABITAT="resolution=${TRAIN_RESOLUTIONS}, num_views=${HABITAT_NUM_VIEWS}, n_corres=8192, nneg=0.5,"
ARGS2="aug_crop='auto', transform=ColorJitter,"

# 3M target, scaled from the actual 200,096-scene H10OWG manifest distribution.
N_BLEND=462_138
N_MEGA=461_748
N_ARKIT=366_484
N_SCANNETPP=307_817
N_OMNIWORLDGAME=307_053
N_WAYMO=299_062
N_HABITAT=286_243
N_CO3D=193_857
N_WILDRGBD=153_961
N_STATIC=153_946
N_VIRTUALKITTI2=7_691

TRAIN_BLEND="${N_BLEND} @ BlendedMVS(ROOT='${ROOT}blendedmvs', split='train', ${ARGS1} ${ARGS2})"
TRAIN_MEGA="${N_MEGA} @ MegaDepth(ROOT='${ROOT}megadepth', split='train', ${ARGS1} ${ARGS2})"
TRAIN_ARKIT="${N_ARKIT} @ ARKitScenes(ROOT='${ROOT}arkitscenes', split='train', ${ARGS1} ${ARGS2})"
TRAIN_SCANNETPP="${N_SCANNETPP} @ ScanNetpp(ROOT='${ROOT}scannetpp', split='train', ${ARGS1} ${ARGS2})"
TRAIN_OMNIWORLDGAME="${N_OMNIWORLDGAME} @ OmniWorldGame(ROOT='${OWG_ROOT}', split='train', ${ARGS1} ${ARGS2})"
TRAIN_WAYMO="${N_WAYMO} @ Waymo(ROOT='${ROOT}waymo_open_dataset_v_1_4_2', split='train', ${ARGS1} ${ARGS2})"
TRAIN_HABITAT="${N_HABITAT} @ Habitat(100000, ROOT='${ROOT}habitat', split='train', ${ARGS1_HABITAT} ${ARGS2})"
TRAIN_CO3D="${N_CO3D} @ Co3d(ROOT='${ROOT}co3d', split='train', ${ARGS1} ${ARGS2})"
TRAIN_WILDRGBD="${N_WILDRGBD} @ WildRGBD(ROOT='${ROOT}wildrgbd', split='train', ${ARGS1} ${ARGS2} mask_bg='rand')"
TRAIN_STATIC="${N_STATIC} @ StaticThings3D(ROOT='${ROOT}staticthings3d', ${ARGS1} ${ARGS2})"
TRAIN_VIRTUALKITTI2="${N_VIRTUALKITTI2} @ VirtualKitti2(ROOT='${ROOT}virtualkitti2', split='train', ${ARGS1} ${ARGS2})"

TRAIN_TERMS=(
  "${TRAIN_BLEND}"
  "${TRAIN_MEGA}"
  "${TRAIN_ARKIT}"
  "${TRAIN_SCANNETPP}"
  "${TRAIN_OMNIWORLDGAME}"
  "${TRAIN_WAYMO}"
  "${TRAIN_HABITAT}"
  "${TRAIN_CO3D}"
  "${TRAIN_WILDRGBD}"
  "${TRAIN_STATIC}"
  "${TRAIN_VIRTUALKITTI2}"
)
TRAIN_DS="$(join_by_plus "${TRAIN_TERMS[@]}")"

mkdir -p "${TRAIN_OUT_ROOT}"
rm -f "${TRAIN_OUT_ROOT}/${INDEX_NAME}" "${TRAIN_OUT_ROOT}/${META_NAME}"

srun \
  --environment=nane \
  --ntasks=1 \
  --cpus-per-task="${SLURM_CPUS_PER_TASK:-288}" \
  --container-workdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker \
  env \
    TRAIN_OUT_ROOT="${TRAIN_OUT_ROOT}" \
    TRAIN_DS="${TRAIN_DS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    NUM_WORKERS="${NUM_WORKERS}" \
    BATCH_WORKERS="${BATCH_WORKERS}" \
    SEED="${SEED}" \
    PARTS="${PARTS}" \
    PART_ID="${PART_ID}" \
    ID_OFFSET="${ID_OFFSET}" \
    INDEX_NAME="${INDEX_NAME}" \
    META_NAME="${META_NAME}" \
    MAX_SAMPLES="${MAX_SAMPLES}" \
  bash -lc '
    source /users/fraji/venvs/nane/bin/activate
    set -euo pipefail
    cmd=(
      python -m scripts.precompute.build_manifest
      --out_root "${TRAIN_OUT_ROOT}"
      --dataset "${TRAIN_DS}"
      --batch_size "${BATCH_SIZE}"
      --num_workers "${NUM_WORKERS}"
      --batch_workers "${BATCH_WORKERS}"
      --seed "${SEED}"
      --num_parts "${PARTS}"
      --part_id "${PART_ID}"
      --id_offset "${ID_OFFSET}"
      --index_name "${INDEX_NAME}"
      --meta_name "${META_NAME}"
    )
    if [[ "${MAX_SAMPLES}" -gt 0 ]]; then
      cmd+=(--max_samples "${MAX_SAMPLES}")
    fi
    "${cmd[@]}"
  '
