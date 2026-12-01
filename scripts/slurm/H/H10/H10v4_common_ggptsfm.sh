#!/bin/bash

set -euo pipefail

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

: "${PRETRAINED_CKPT:?PRETRAINED_CKPT must be set by wrapper}"

TRAIN_ROOT="${TRAIN_ROOT:-datasets/mast3r_preprocessed_data/precomputed/train_epoch00_h10}"
TRAIN_DATASET_SEED="${TRAIN_DATASET_SEED:-0}"
TRAIN_SFM_KIND="${TRAIN_SFM_KIND:-ggptsfm_dlt}"
TEST_SFM_KIND="${TEST_SFM_KIND:-${TRAIN_SFM_KIND}}"
TEST_ROOT_SCANNETPP_4="${TEST_ROOT_SCANNETPP_4-datasets/mast3r_preprocessed_data/precomputed/test_h10_scannetpp_4}"
TEST_ROOT_ETH3D_4="${TEST_ROOT_ETH3D_4-datasets/mast3r_preprocessed_data/precomputed/test_h10_eth3d_4}"
TEST_ROOT_TANDT_4="${TEST_ROOT_TANDT_4-datasets/mast3r_preprocessed_data/precomputed/test_h10_tandt_4}"
TEST_ROOT_4DDRESS="${TEST_ROOT_4DDRESS-datasets/mast3r_preprocessed_data/precomputed/test_h10_4ddress}"
GGPTSFM_PAYLOAD_ROOT="${GGPTSFM_PAYLOAD_ROOT:-}"
GGPTSFM_PAYLOAD_DATASET_NAME="${GGPTSFM_PAYLOAD_DATASET_NAME:-}"
KNOWN_INTR_PROB="${KNOWN_INTR_PROB:-0.0}"
SCORE_VARIANT="${SCORE_VARIANT:-cache_default}"
FILTER_FOV="${FILTER_FOV:-}"
FILTER_ROT="${FILTER_ROT:-}"
FILTER_TRANS="${FILTER_TRANS:-}"
FILTER_ACTION="${FILTER_ACTION:-drop_cache}"
SCAFFOLD_FALLBACK_MODE="${SCAFFOLD_FALLBACK_MODE:-alternate_cache_then_gt}"
USE_SCAFFOLD_SCORES="${USE_SCAFFOLD_SCORES:-False}"
SCAFFOLD_SCORE_LOG1P="${SCAFFOLD_SCORE_LOG1P:-True}"
MATCH_BLOCKSIZE="${MATCH_BLOCKSIZE:-8192}"
MODEL_OUTPUT_MODE="${MODEL_OUTPUT_MODE:-pts3d+desc24}"
MATCHING_LOSS_ENABLED="${MATCHING_LOSS_ENABLED:-True}"
SFM_GT_OVERLAP_MODE="${SFM_GT_OVERLAP_MODE:-all_views_dense}"
SFM_TRAIN_GT_PROB="${SFM_TRAIN_GT_PROB:-0.4}"
BATCH_SIZE="${BATCH_SIZE:-2}"
ACCUM_ITER="${ACCUM_ITER:-1}"
SFM_POINTS_N="${SFM_POINTS_N:-65536}"
SFM_POINTS_N_MIN="${SFM_POINTS_N_MIN:-30720}"
SFM_POINTS_N_MAX="${SFM_POINTS_N_MAX:-65536}"
SFM_POINTS_N_DIV10_PROB="${SFM_POINTS_N_DIV10_PROB:-0.1}"
POINT_FORCE_MODE="${POINT_FORCE_MODE:-add_with_points}"
POINT_FORCE_RATIO_MIN="${POINT_FORCE_RATIO_MIN:-1.0}"
POINT_FORCE_RATIO_MAX="${POINT_FORCE_RATIO_MAX:-1.0}"
POINT_FORCE_RATIO_BASIS="${POINT_FORCE_RATIO_BASIS:-eligible_tokens}"
POINT_FORCE_APPLY_IN_EVAL="${POINT_FORCE_APPLY_IN_EVAL:-True}"
POINT_FORCE_ADD_ONLY_PROBABILITY="${POINT_FORCE_ADD_ONLY_PROBABILITY:-0.0}"
POINT_FORCE_REPLACE_RATIO_MIN="${POINT_FORCE_REPLACE_RATIO_MIN:-0.0}"
POINT_FORCE_REPLACE_RATIO_MAX="${POINT_FORCE_REPLACE_RATIO_MAX:-1.0}"
POINT_TOKEN_DROP_RATIO_MIN="${POINT_TOKEN_DROP_RATIO_MIN:-0.05}"
POINT_TOKEN_DROP_RATIO_MAX="${POINT_TOKEN_DROP_RATIO_MAX:-0.72}"
POW3R_POINT_INJECT_MODE="${POW3R_POINT_INJECT_MODE:-none}"
POW3R_POINT_INJECT_BLOCK_IDX="${POW3R_POINT_INJECT_BLOCK_IDX:-0}"
FREEZE="${FREEZE:-encoder}"
LR="${LR:-2e-5}"
MIN_LR="${MIN_LR:-5e-07}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-1.2}"
EPOCHS="${EPOCHS:-6}"
MAX_TRAIN_UPDATES="${MAX_TRAIN_UPDATES:-0}"
LR_SCHEDULE_UNITS="${LR_SCHEDULE_UNITS:-epochs}"
WANDB_PROJECT="${WANDB_PROJECT:-mast3r_01feb26}"
EXTRA_TRAIN_LOSSES="${EXTRA_TRAIN_LOSSES:-}"
SAVE_EVERY_UPDATES="${SAVE_EVERY_UPDATES:-400}"
GRAD_AUDIT_FREQ="${GRAD_AUDIT_FREQ:-50}"

if [[ -n "${FILTER_FOV}" || -n "${FILTER_ROT}" || -n "${FILTER_TRANS}" ]]; then
  if [[ -z "${FILTER_FOV}" || -z "${FILTER_ROT}" || -z "${FILTER_TRANS}" ]]; then
    echo "FILTER_FOV/FILTER_ROT/FILTER_TRANS must be set together." >&2
    exit 2
  fi
fi
if [[ -n "${GGPTSFM_PAYLOAD_ROOT}" || -n "${GGPTSFM_PAYLOAD_DATASET_NAME}" ]]; then
  if [[ -z "${GGPTSFM_PAYLOAD_ROOT}" || -z "${GGPTSFM_PAYLOAD_DATASET_NAME}" ]]; then
    echo "GGPTSFM_PAYLOAD_ROOT and GGPTSFM_PAYLOAD_DATASET_NAME must be set together." >&2
    exit 2
  fi
  if [[ "${KNOWN_INTR_PROB}" != "0.0" ]]; then
    echo "GGPTSFM_PAYLOAD_ROOT cannot be combined with KNOWN_INTR_PROB; payload-backed training does not use scaffold_known_intr_*." >&2
    exit 2
  fi
fi
case "${MATCHING_LOSS_ENABLED}" in
  True|False) ;;
  *)
    echo "MATCHING_LOSS_ENABLED must be True or False, got '${MATCHING_LOSS_ENABLED}'." >&2
    exit 2
    ;;
esac
if [[ "${MATCHING_LOSS_ENABLED}" == "True" && "${MODEL_OUTPUT_MODE}" != pts3d+desc* ]]; then
  echo "MATCHING_LOSS_ENABLED=True requires MODEL_OUTPUT_MODE to include descriptors, got '${MODEL_OUTPUT_MODE}'." >&2
  exit 2
fi

if [[ -n "${GGPTSFM_PAYLOAD_ROOT}" ]]; then
  TRAIN_DS="PrecomputedDataset(ROOT='${TRAIN_ROOT}', pair_sampling='random', seed=${TRAIN_DATASET_SEED}, use_scaffold=True, allow_missing_scaffold=True, ggptsfm_payload_root='${GGPTSFM_PAYLOAD_ROOT}', ggptsfm_payload_dataset_name='${GGPTSFM_PAYLOAD_DATASET_NAME}', scaffold_score_variant='${SCORE_VARIANT}', scaffold_fallback_mode='${SCAFFOLD_FALLBACK_MODE}', aug_monocular=0.005"
  if [[ -n "${FILTER_FOV}" ]]; then
    TRAIN_DS+=", scaffold_filter_max_fov_error_deg=${FILTER_FOV}, scaffold_filter_max_pose_rot_error_deg=${FILTER_ROT}, scaffold_filter_max_pose_trans_error_deg=${FILTER_TRANS}, scaffold_filter_action='${FILTER_ACTION}'"
  fi
  TRAIN_DS+=")"
else
  TRAIN_DS="PrecomputedDataset(ROOT='${TRAIN_ROOT}', pair_sampling='random', seed=${TRAIN_DATASET_SEED}, use_scaffold=True, allow_missing_scaffold=True, scaffold_dir='${TRAIN_ROOT}/shard_all/${TRAIN_SFM_KIND}', scaffold_score_variant='${SCORE_VARIANT}', scaffold_fallback_mode='${SCAFFOLD_FALLBACK_MODE}', aug_monocular=0.005"
  if [[ "${KNOWN_INTR_PROB}" != "0.0" ]]; then
    TRAIN_DS+=", scaffold_known_intr_dir='${TRAIN_ROOT}/shard_all/${TRAIN_SFM_KIND}_known_intr', scaffold_known_intr_prob=${KNOWN_INTR_PROB}"
  fi
  if [[ -n "${FILTER_FOV}" ]]; then
    TRAIN_DS+=", scaffold_filter_max_fov_error_deg=${FILTER_FOV}, scaffold_filter_max_pose_rot_error_deg=${FILTER_ROT}, scaffold_filter_max_pose_trans_error_deg=${FILTER_TRANS}, scaffold_filter_action='${FILTER_ACTION}'"
  fi
  TRAIN_DS+=")"
fi

TEST_TERMS=(
)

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

GEOMETRY_TRAIN_CRITERION="ConfLoss(Regr3D(L21, norm_mode='avg_dis'), alpha=0.2)"
MATCHING_TRAIN_CRITERION="0.075*ConfMatchingLoss(MatchingLoss(InfoNCE(mode='proper', temperature=0.05), negatives_padding=0, blocksize=${MATCH_BLOCKSIZE}), alpha=10.0, confmode='mean')"
GEOMETRY_TEST_CRITERION="Regr3D(L21, norm_mode='avg_dis', sky_loss_value=0)"
MATCHING_TEST_CRITERION="-1.*MatchingLoss(APLoss(nq='torch', fp=torch.float16), negatives_padding=12288)"
if [[ "${MATCHING_LOSS_ENABLED}" == "True" ]]; then
  BASE_TRAIN_CRITERION="$(join_by_plus "${GEOMETRY_TRAIN_CRITERION}" "${MATCHING_TRAIN_CRITERION}")"
  TEST_CRITERION_DEFAULT="$(join_by_plus "${GEOMETRY_TEST_CRITERION}" "${MATCHING_TEST_CRITERION}")"
else
  BASE_TRAIN_CRITERION="${GEOMETRY_TRAIN_CRITERION}"
  TEST_CRITERION_DEFAULT="${GEOMETRY_TEST_CRITERION}"
fi
if [[ -n "${EXTRA_TRAIN_LOSSES}" ]]; then
  TRAIN_CRITERION_DEFAULT="$(join_by_plus "${BASE_TRAIN_CRITERION}" "${EXTRA_TRAIN_LOSSES}")"
else
  TRAIN_CRITERION_DEFAULT="${BASE_TRAIN_CRITERION}"
fi
TRAIN_CRITERION="${TRAIN_CRITERION:-${TRAIN_CRITERION_DEFAULT}}"
TEST_CRITERION="${TEST_CRITERION:-${TEST_CRITERION_DEFAULT}}"
MODEL_EXPR="AsymmetricMASt3RWithPointsInputV4(pos_embed='RoPE100', patch_embed_cls='ManyAR_PatchEmbed', img_size=(512, 512), head_type='catmlp+dpt', output_mode='${MODEL_OUTPUT_MODE}', depth_mode=('exp', -inf, inf), conf_mode=('exp', 1, inf), enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12, dec_num_heads=12, two_confs=True, desc_conf_mode=('exp', 0, inf), dec_attn_entropy_training_num_tokens=768, use_scaffold_scores=${USE_SCAFFOLD_SCORES}, scaffold_score_log1p=${SCAFFOLD_SCORE_LOG1P}, use_offset_within_patch=True, point_inject_block_idx=4, point_self_attn_depth=4, point_force_mode='${POINT_FORCE_MODE}', point_force_ratio_min=${POINT_FORCE_RATIO_MIN}, point_force_ratio_max=${POINT_FORCE_RATIO_MAX}, point_force_ratio_basis='${POINT_FORCE_RATIO_BASIS}', point_force_apply_in_eval=${POINT_FORCE_APPLY_IN_EVAL}, point_force_add_only_probability=${POINT_FORCE_ADD_ONLY_PROBABILITY}, point_force_replace_ratio_min=${POINT_FORCE_REPLACE_RATIO_MIN}, point_force_replace_ratio_max=${POINT_FORCE_REPLACE_RATIO_MAX}, point_token_drop_ratio_min=${POINT_TOKEN_DROP_RATIO_MIN}, point_token_drop_ratio_max=${POINT_TOKEN_DROP_RATIO_MAX}, pow3r_point_inject_mode='${POW3R_POINT_INJECT_MODE}', pow3r_point_inject_block_idx=${POW3R_POINT_INJECT_BLOCK_IDX})"

if [[ ! -f "${PRETRAINED_CKPT}" ]]; then
  echo "Missing pretrained checkpoint: ${PRETRAINED_CKPT}" >&2
  exit 2
fi

echo "START TIME: $(date)"
set -x
cat "$0"

DIR=$(realpath .)
echo "WORKDIR: $DIR"
GPUS_PER_NODE=$SLURM_GPUS_ON_NODE
NNODES=$SLURM_NNODES
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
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
  --pretrained "${PRETRAINED_CKPT}"
  --lr "${LR}" --min_lr "${MIN_LR}" --warmup_epochs "${WARMUP_EPOCHS}" --epochs "${EPOCHS}" --batch_size "${BATCH_SIZE}" --accum_iter "${ACCUM_ITER}" --max_train_updates "${MAX_TRAIN_UPDATES}" --lr_schedule_units "${LR_SCHEDULE_UNITS}"
  --sfm_backend ggptsfm-precomputed --sfm_train_gt_prob "${SFM_TRAIN_GT_PROB}" --sfm_gt_overlap_mode "${SFM_GT_OVERLAP_MODE}" --sfm_iters 2 --iter_loss_weights "" --sfm_points_n "${SFM_POINTS_N}" --sfm_points_pct 0 --sfm_min_point_score 0.0 --sfm_scale_mode pred
  --sfm_eval_backends "gt,ggptsfm-precomputed"
  --sfm_points_n_min "${SFM_POINTS_N_MIN}" --sfm_points_n_max "${SFM_POINTS_N_MAX}" --sfm_points_n_div10_prob "${SFM_POINTS_N_DIV10_PROB}"
  --save_freq 1 --keep_freq 1 --save_every_updates "${SAVE_EVERY_UPDATES}" --eval_freq 1 --print_freq 10 --disable_cudnn_benchmark --eval_at_start
  --grad_audit --grad_audit_freq "${GRAD_AUDIT_FREQ}"
  --freeze "${FREEZE}" --wandb_project "${WANDB_PROJECT}" --output_dir "logs/${EXPERIMENT_NAME}"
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
