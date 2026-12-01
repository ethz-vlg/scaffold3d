#!/bin/bash
# H17_07: official Pow3R architecture trained in the H17 GGPT-SfM loop, but
# initialized from shape-compatible MASt3R weights instead of the Pow3R
# checkpoint. Pow3R-specific conditioning modules and linear heads stay random.
#SBATCH --job-name=mast3r/H17_07_pow3r_official_from_mast3r_h15-3m.001_lr2e-5
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --partition=normal
#SBATCH --account=a0129
#SBATCH --time=12:00:00
#SBATCH --dependency=singleton
#SBATCH --output=./logs/slurm_logs/%x-%j.out
#SBATCH --error=./logs/slurm_logs/%x-%j.out
#SBATCH --chdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker

set -euo pipefail

if [[ "$#" -ne 0 && "$#" -ne 2 ]]; then
  echo "Usage: $0 [LR MIN_LR]" >&2
  exit 2
fi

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

MAST3R_INIT_CKPT="checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
POW3R_SCAFFOLD_FUSION_MODE="${POW3R_SCAFFOLD_FUSION_MODE:-depth_encoder}"
POW3R_DECODER_FUSION_BLOCK_IDX="${POW3R_DECODER_FUSION_BLOCK_IDX:-4}"
TRAIN_ROOT="/capstor/scratch/cscs/fraji/datasets/mast3r_preprocessed_data/precomputed/train_epoch00_h15_3m"
GGPTSFM_PAYLOAD_ROOT="/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/h15_3m_ffgt_payloads"
GGPTSFM_PAYLOAD_DATASET_NAME="h15_3m_gtgeo"
TRAIN_SFM_KIND="ggptsfm_dlt"
TEST_SFM_KIND="${TRAIN_SFM_KIND}"
SCORE_VARIANT="cache_default"
SCAFFOLD_FALLBACK_MODE="alternate_cache_then_gt"
FILTER_FOV="3"
FILTER_ROT="5"
FILTER_TRANS="5"
FILTER_ACTION="drop_cache"
SFM_GT_OVERLAP_MODE="all_views_dense"
SFM_TRAIN_GT_PROB="0.4"
SFM_POINTS_N="65536"
SFM_POINTS_N_MIN="30720"
SFM_POINTS_N_MAX="65536"
SFM_POINTS_N_DIV10_PROB="0.1"

BATCH_SIZE="2"
ACCUM_ITER="1"
LR="${1:-2e-5}"
MIN_LR="${2:-5e-07}"
MAX_TRAIN_UPDATES="540000"
LR_SCHEDULE_UNITS="updates"
EPOCHS="2"
WARMUP_EPOCHS="0.2884646"
SAVE_EVERY_UPDATES="400"
GRAD_AUDIT_FREQ="200"
WANDB_PROJECT="mast3r_01feb26"
export WANDB_MODE="online"

TEST_ROOT_SCANNETPP_4=""
TEST_ROOT_ETH3D_4="datasets/mast3r_preprocessed_data/precomputed/test_h10_eth3d_4"
TEST_ROOT_TANDT_4="datasets/mast3r_preprocessed_data/precomputed/test_h10_tandt_4"
TEST_ROOT_4DDRESS=""

TRAIN_DS="PrecomputedDataset(ROOT='${TRAIN_ROOT}', pair_sampling='random', seed=0, use_scaffold=True, allow_missing_scaffold=True, ggptsfm_payload_root='${GGPTSFM_PAYLOAD_ROOT}', ggptsfm_payload_dataset_name='${GGPTSFM_PAYLOAD_DATASET_NAME}', scaffold_score_variant='${SCORE_VARIANT}', scaffold_fallback_mode='${SCAFFOLD_FALLBACK_MODE}', aug_monocular=0.005, scaffold_filter_max_fov_error_deg=${FILTER_FOV}, scaffold_filter_max_pose_rot_error_deg=${FILTER_ROT}, scaffold_filter_max_pose_trans_error_deg=${FILTER_TRANS}, scaffold_filter_action='${FILTER_ACTION}')"

TEST_TERMS=()
append_test_term() {
  local root="$1"
  if [[ -z "${root}" ]]; then
    return
  fi
  if [[ ! -f "${root}/index.jsonl" ]]; then
    echo "Missing test manifest index.jsonl: ${root}/index.jsonl" >&2
    exit 2
  fi
  TEST_TERMS+=("PrecomputedDataset(ROOT='${root}', pair_sampling='first', seed=0, use_scaffold=True, allow_missing_scaffold=False, scaffold_dir='${root}/shard_all/${TEST_SFM_KIND}', scaffold_score_variant='${SCORE_VARIANT}')")
}
append_test_term "${TEST_ROOT_SCANNETPP_4}"
append_test_term "${TEST_ROOT_ETH3D_4}"
append_test_term "${TEST_ROOT_TANDT_4}"
append_test_term "${TEST_ROOT_4DDRESS}"
if [[ "${#TEST_TERMS[@]}" -eq 0 ]]; then
  echo "At least one test dataset root must be configured." >&2
  exit 2
fi
TEST_DS="$(join_by_plus "${TEST_TERMS[@]}")"

MODEL_EXPR="Pow3RTrainingAdapter(repo_root='.', init_source='mast3r', init_checkpoint='${MAST3R_INIT_CKPT}', scaffold_fusion_mode='${POW3R_SCAFFOLD_FUSION_MODE}', pointmap_decoder_block_idx=${POW3R_DECODER_FUSION_BLOCK_IDX})"
TRAIN_CRITERION="ConfLoss(Regr3D(L21, norm_mode='avg_dis'), alpha=0.2)"
TEST_CRITERION="Regr3D(L21, norm_mode='avg_dis', sky_loss_value=0)"

echo "START TIME: $(date)"
set -x
cat "$0"

DIR=$(realpath .)
echo "WORKDIR: $DIR"
GPUS_PER_NODE=$SLURM_GPUS_ON_NODE
NNODES=$SLURM_NNODES
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$((10000 + (SLURM_JOB_ID % 50000)))
EXPERIMENT_NAME=$SLURM_JOB_NAME

LAUNCHER="python -u -m torch.distributed.run \
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank \$SLURM_PROCID \
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
    --rdzv_backend c10d \
    --max_restarts 0 \
    --role \$(hostname -s|tr -dc '0-9'): \
    --tee 3 \
    "

PROGRAM=(train_mast3r.py
  --train_dataset "${TRAIN_DS}"
  --test_dataset "${TEST_DS}"
  --train_criterion "${TRAIN_CRITERION}"
  --test_criterion "${TEST_CRITERION}"
  --model "${MODEL_EXPR}"
  --lr "${LR}" --min_lr "${MIN_LR}" --warmup_epochs "${WARMUP_EPOCHS}" --epochs "${EPOCHS}" --batch_size "${BATCH_SIZE}" --accum_iter "${ACCUM_ITER}" --max_train_updates "${MAX_TRAIN_UPDATES}" --lr_schedule_units "${LR_SCHEDULE_UNITS}"
  --sfm_backend ggptsfm-precomputed --sfm_train_gt_prob "${SFM_TRAIN_GT_PROB}" --sfm_gt_overlap_mode "${SFM_GT_OVERLAP_MODE}" --sfm_iters 2 --iter_loss_weights "" --sfm_points_n "${SFM_POINTS_N}" --sfm_points_pct 0 --sfm_min_point_score 0.0 --sfm_scale_mode pred
  --sfm_eval_backends "gt,ggptsfm-precomputed"
  --sfm_points_n_min "${SFM_POINTS_N_MIN}" --sfm_points_n_max "${SFM_POINTS_N_MAX}" --sfm_points_n_div10_prob "${SFM_POINTS_N_DIV10_PROB}"
  --save_freq 1 --keep_freq 1 --save_every_updates "${SAVE_EVERY_UPDATES}" --eval_freq 1 --print_freq 10 --disable_cudnn_benchmark --eval_at_start
  --grad_audit --grad_audit_freq "${GRAD_AUDIT_FREQ}"
  --freeze none --wandb_project "${WANDB_PROJECT}" --output_dir "logs/${EXPERIMENT_NAME}"
)

SRUN_ARGS=" \
    -ul \
    --environment=nane \
    --container-workdir=$DIR \
    --wait=60 \
    --kill-on-bad-exit=1 \
    --jobid $SLURM_JOB_ID \
    "

mkdir -p "logs/${EXPERIMENT_NAME}"
srun $SRUN_ARGS bash -lc '
  source /users/fraji/venvs/nane/bin/activate
  exec '"$LAUNCHER"' "$@"
' bash "${PROGRAM[@]}" 2>&1 | tee -a "logs/${EXPERIMENT_NAME}/main_log.txt"

echo "END TIME: $(date)"
