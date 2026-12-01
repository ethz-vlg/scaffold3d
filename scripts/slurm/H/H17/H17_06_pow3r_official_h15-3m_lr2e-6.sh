#!/bin/bash
# H17_06 low-LR sweep: official Pow3R trained in the H17 GGPT-SfM loop.
# Uses the same payload/script as the canonical H17_06 run, but with 0.1x LR.
#SBATCH --job-name=mast3r/H17_06_pow3r_official_h15-3m.003_symfix_lr2e-6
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

exec bash scripts/slurm/H/H17/H17_06_pow3r_official_h15-3m.sh "2e-6" "5e-08"
