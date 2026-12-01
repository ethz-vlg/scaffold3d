#!/bin/bash
# H17_16: H17_07 with official Pow3R intrinsics/rays and pose conditioning,
# but sparse XYZ+mask pointmaps are fused into decoder tokens.
#SBATCH --job-name=mast3r/H17_16_pow3r_official_pointmapdec_from_mast3r_h15-3m.001_lr2e-5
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

export POW3R_SCAFFOLD_FUSION_MODE="pointmap_decoder"
export POW3R_DECODER_FUSION_BLOCK_IDX="4"

exec bash scripts/slurm/H/H17/H17_07_pow3r_official_from_mast3r_h15-3m.sh "$@"
