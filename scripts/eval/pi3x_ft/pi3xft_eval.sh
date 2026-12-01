#!/bin/bash
# Evaluate a finetuned Pi3X checkpoint under the H16 SC_SP protocol on the
# main-5 datasets and fold the rows into the H16 report. One submission per
# checkpoint (rows are distinguished by the __pi3xft-<TAG> suffix, so all
# checkpoints share ROOT and the report's registered extra source root):
#   CKPT=logs/pi3x_train/I01_00_base_4d.002/checkpoint_final.pth TAG=I01_00_base_4d.002 \
#     sbatch --job-name=pi3x_eval/pi3xft_I01_00 scripts/eval/pi3x_ft/pi3xft_eval.sh
#   CKPT=logs/pi3x_train/I02_00_base_2d.002/checkpoint_final.pth TAG=I02_00_base_2d.002 \
#     sbatch --job-name=pi3x_eval/pi3xft_I02_00 scripts/eval/pi3x_ft/pi3xft_eval.sh
#   CKPT=logs/pi3x_train/I02_06_base_1d.002/checkpoint_final.pth TAG=I02_06_base_1d.002 \
#     sbatch --job-name=pi3x_eval/pi3xft_I02_06 scripts/eval/pi3x_ft/pi3xft_eval.sh
# Disk caches are keyed by checkpoint path+mtime, so checkpoints never share
# cached predictions. Report rows must be registered in
# H16_PI3X_FT_REPORT_CKPT_TAGS (h16_protocol.py) to show up in H16.html.
# Resubmitting after a timeout is safe: --skip_existing resumes at the task
# level and the per-scene ff/geom disk caches survive.
#SBATCH --job-name=pi3x_eval/pi3xft_eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --partition=normal
#SBATCH --account=a0129
#SBATCH --time=01:30:00
#SBATCH --output=./logs/slurm_logs/%x-%j.out
#SBATCH --error=./logs/slurm_logs/%x-%j.out
#SBATCH --chdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker

set -euo pipefail

CKPT="${CKPT:?set CKPT=<path to checkpoint_final.pth>}"
TAG="${TAG:?set TAG=<training run id, e.g. I01_00_base_4d.002>}"
ROOT="${ROOT:-/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/pi3xft_main5_20260713}"
DATASETS="${DATASETS:-scannetpp_4,eth3d_4,tandt_4,4ddress,mvdvrk}"
METHODS="${METHODS:-ggpt_init_pi3x,ggpt_dlt_pi3x,pi3x_with_dlt_cams_and_points,pi3x_with_pi3x_dlt_cams}"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"

srun --environment=nane bash -lc "
  source /users/fraji/venvs/nane/bin/activate
  set -euo pipefail
  python scripts/slurm/H/H16/run_h16_local.py \
    --output_root '${ROOT}' \
    --datasets_csv '${DATASETS}' \
    --methods_csv '${METHODS}' \
    --pi3x_ckpt '${CKPT}' \
    --pi3x_ckpt_tag '${TAG}' \
    --gpu_ids 0,1,2,3 \
    --jobs_per_gpu ${JOBS_PER_GPU} \
    --skip_existing \
    --status_path '${ROOT}/status_${TAG}.json' \
    --controller_log_path '${ROOT}/controller_${TAG}.log'
"
