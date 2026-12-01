#!/bin/bash
# H04 v4 add_always (3 epochs): precomputed train_epoch00_h04, GT-injected iterative training.
#SBATCH --job-name=mast3r/H04v4_04_add_always.001
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --partition=normal
#SBATCH --account=a143
#SBATCH --time=12:00:00
#SBATCH --dependency=singleton
#SBATCH --mail-type=BEGIN,END
#SBATCH --mail-user=frano.rajic@inf.ethz.ch
#SBATCH --output=./logs/slurm_logs/%x-%j.out
#SBATCH --error=./logs/slurm_logs/%x-%j.out
#SBATCH --chdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker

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

TRAIN_DS="PrecomputedDataset(ROOT='datasets/mast3r_preprocessed_data/precomputed/train_epoch00_h04', pair_sampling='random', seed=0, use_scaffold=False, allow_missing_scaffold=False, aug_monocular=0.005)"

TEST_TERMS=(
  "PrecomputedDataset(ROOT='datasets/mast3r_preprocessed_data/precomputed/test_epoch0_scannetpp_4', pair_sampling='first', seed=0, use_scaffold=False, allow_missing_scaffold=False)"
  "PrecomputedDataset(ROOT='datasets/mast3r_preprocessed_data/precomputed/test_epoch0_eth3d_4', pair_sampling='first', seed=0, use_scaffold=False, allow_missing_scaffold=False)"
  "PrecomputedDataset(ROOT='datasets/mast3r_preprocessed_data/precomputed/test_epoch0_tandt_4', pair_sampling='first', seed=0, use_scaffold=False, allow_missing_scaffold=False)"
  "PrecomputedDataset(ROOT='datasets/mast3r_preprocessed_data/precomputed/test_epoch0_4ddress', pair_sampling='first', seed=0, use_scaffold=False, allow_missing_scaffold=False)"
  "PrecomputedDataset(ROOT='datasets/mast3r_preprocessed_data/precomputed/test_epoch0_mvdvrk', pair_sampling='first', seed=0, use_scaffold=False, allow_missing_scaffold=False)"
)
TEST_DS="$(join_by_plus "${TEST_TERMS[@]}")"

TRAIN_CRITERION="ConfLoss(Regr3D(L21, norm_mode='avg_dis'), alpha=0.2) + 0.075*ConfMatchingLoss(MatchingLoss(InfoNCE(mode='proper', temperature=0.05), negatives_padding=0, blocksize=8192), alpha=10.0, confmode='mean')"
TEST_CRITERION="Regr3D(L21, norm_mode='avg_dis', sky_loss_value=0) + -1.*MatchingLoss(APLoss(nq='torch', fp=torch.float16), negatives_padding=12288)"
MODEL_EXPR="AsymmetricMASt3RWithPointsInputV4(pos_embed='RoPE100', patch_embed_cls='ManyAR_PatchEmbed', img_size=(512, 512), head_type='catmlp+dpt', output_mode='pts3d+desc24', depth_mode=('exp', -inf, inf), conf_mode=('exp', 1, inf), enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12, dec_num_heads=12, two_confs=True, desc_conf_mode=('exp', 0, inf), dec_attn_entropy_training_num_tokens=768, use_scaffold_scores=False, use_offset_within_patch=True, point_inject_block_idx=4, point_self_attn_depth=4, point_force_mode='add_with_points', point_force_ratio_min=1.0, point_force_ratio_max=1.0, point_force_ratio_basis='eligible_tokens', point_force_apply_in_eval=True, point_token_drop_ratio_min=0.05, point_token_drop_ratio_max=0.9)"
PRETRAINED_CKPT="logs/mast3r/H02v4_10_replace20_50.002/checkpoint-last.pth"

if [[ ! -f "${PRETRAINED_CKPT}" ]]; then
  echo "Missing pretrained checkpoint: ${PRETRAINED_CKPT}" >&2
  exit 2
fi

echo "START TIME: $(date)"
set -euo pipefail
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
  --lr 2e-5 --min_lr 5e-07 --warmup_epochs 2 --epochs 10 --batch_size 2 --accum_iter 1
  --sfm_backend gt --sfm_iters 2 --iter_loss_weights "" --sfm_points_n 10240 --sfm_points_pct 0 --sfm_min_point_score 0.0
  --sfm_points_n_min 1024 --sfm_points_n_max 65536 --sfm_points_n_div10_prob 0.1
  --save_freq 1 --keep_freq 1 --save_every_updates 400 --eval_freq 1 --print_freq 10 --disable_cudnn_benchmark --eval_at_start
  --grad_audit --grad_audit_freq 50
  --freeze encoder --wandb_project mast3r_01feb26 --output_dir "logs/${EXPERIMENT_NAME}"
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
