#!/bin/bash
# H17_05: H17_01 recipe with Pow3R-style sparse-depth patch embeddings injected
# into the decoder at Scaffold3D's normal point-injection block. This keeps the
# decoder-side conditioning location but replaces sparse point tokens with a
# Pow3R-like patch-grid encoding while keeping the usual frozen image encoder.
#SBATCH --job-name=mast3r/H17_05_pow3rdec_h15-3m.001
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

PRETRAINED_CKPT="checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
TRAIN_ROOT="/capstor/scratch/cscs/fraji/datasets/mast3r_preprocessed_data/precomputed/train_epoch00_h15_3m"
GGPTSFM_PAYLOAD_ROOT="/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/h15_3m_ffgt_payloads"
GGPTSFM_PAYLOAD_DATASET_NAME="h15_3m_gtgeo"
TRAIN_SFM_KIND="ggptsfm_dlt"
TEST_SFM_KIND="ggptsfm_dlt"
SFM_TRAIN_GT_PROB="0.4"
SCORE_VARIANT="cache_default"
FILTER_FOV="3"
FILTER_ROT="5"
FILTER_TRANS="5"
FILTER_ACTION="drop_cache"
USE_SCAFFOLD_SCORES="False"
SCAFFOLD_SCORE_LOG1P="True"
POINT_FORCE_MODE="none"
POW3R_POINT_INJECT_MODE="decoder"
POW3R_POINT_INJECT_BLOCK_IDX="4"
FREEZE="encoder"

BATCH_SIZE="2"
ACCUM_ITER="1"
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

source "/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker/scripts/slurm/H/H10/H10v4_common_ggptsfm.sh"
