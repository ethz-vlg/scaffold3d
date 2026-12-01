#!/bin/bash
# Same-scaffold conditioned Pi3X rows (paper main-table protocol): Pi3X
# conditioned on the ours-scaffold, with the PAPER'S PER-DATASET scaffold
# config (decoded from tab:main + matched by conditioned Pow3R):
#   scannetpp_4 / eth3d_4 / tandt_4 : h10dga_11 prior + 6/7/7 thresholds
#   4ddress                         : pi3 prior, unthresholded
#   mvdvrk                          : h10dga_11 prior, unthresholded
# The manifest below IS that protocol — a clean checkout reproduces it.
# Public weights by default; pass CKPT/TAG for a finetuned checkpoint:
#   sbatch scripts/eval/pi3x_ft/pi3x_scafcond_eval.sh                        # public
#   CKPT=logs/pi3x_train/I01_00_base_4d.002/checkpoint_final.pth TAG=I01_00_base_4d.002 \
#     sbatch --job-name=pi3x_eval/scafcond_I01_00 scripts/eval/pi3x_ft/pi3x_scafcond_eval.sh
# GTPTS=1 additionally produces the __gtpts_at_dlt oracle variants
# (tab:gt_scaffold_points consistency). Reuses the May h16_main_20260501
# ff/geom caches (the scaffold construction; identical across checkpoints).
#SBATCH --job-name=pi3x_eval/scafcond
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=460000
#SBATCH --partition=normal
#SBATCH --account=a0169
#SBATCH --time=01:30:00
#SBATCH --output=./logs/slurm_logs/%x-%j.out
#SBATCH --error=./logs/slurm_logs/%x-%j.out
#SBATCH --chdir=/capstor/store/cscs/swissai/a136/fraji/xode/mvtracker

set -euo pipefail

CKPT="${CKPT:-}"
TAG="${TAG:-}"
GTPTS="${GTPTS:-0}"
ROOT="${ROOT:-/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/pi3xft_main5_20260713}"
# Both main-table variants by default (the paper keeps both rows):
# cams_and_points (Pi3X's own predicted cameras) and cams_and_points_frozencams
# (scaffold cameras kept fixed via gauge-scaled recomposition). Override
# METHODS with a space-separated subset to run fewer.
METHODS="${METHODS:-cams_and_points cams_and_points_frozencams}"
REUSE_CACHE_ROOT="${REUSE_CACHE_ROOT:-/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_main_20260501}"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"

GTPTS_JSON=$([[ "${GTPTS}" == "1" ]] && echo "true" || echo "false")
MANIFEST="${ROOT}/manifest_scafcond_paper_$(date +%Y%m%d_%H%M%S)_$$.json"
mkdir -p "${ROOT}"
{
  echo "["
  first=1
  for METHOD in ${METHODS}; do
    for entry in \
      'scannetpp_4|pi3x__ggpt_dlt_h10dga_11|, "dlt_reproj": 6, "match_cycle": 7, "match_score": 7' \
      'eth3d_4|pi3x__ggpt_dlt_h10dga_11|, "dlt_reproj": 6, "match_cycle": 7, "match_score": 7' \
      'tandt_4|pi3x__ggpt_dlt_h10dga_11|, "dlt_reproj": 6, "match_cycle": 7, "match_score": 7' \
      '4ddress|pi3x__ggpt_dlt_pi3|' \
      'mvdvrk|pi3x__ggpt_dlt_h10dga_11|'; do
      ds="${entry%%|*}"; rest="${entry#*|}"; stem="${rest%%|*}"; thr="${rest#*|}"
      [[ "${thr}" == "${stem}" ]] && thr=""
      [[ ${first} -eq 0 ]] && echo ","
      first=0
      printf '  {"dataset": "%s", "method": "%s__%s"%s, "gtpts_at_dlt": %s}' \
        "${ds}" "${stem}" "${METHOD}" "${thr}" "${GTPTS_JSON}"
    done
  done
  echo
  echo "]"
} > "${MANIFEST}"

PI3X_ARGS=()
if [[ -n "${CKPT}" ]]; then
  PI3X_ARGS=(--pi3x_ckpt "${CKPT}" --pi3x_ckpt_tag "${TAG:?TAG required with CKPT}")
fi

srun --environment=nane bash -lc "
  source /users/fraji/venvs/nane/bin/activate
  set -euo pipefail
  python scripts/slurm/H/H16/run_h16_local.py \
    --output_root '${ROOT}' \
    --task_manifest_json '${MANIFEST}' \
    --reuse_cache_from_root '${REUSE_CACHE_ROOT}' \
    ${PI3X_ARGS[*]:-} \
    --gpu_ids 0,1,2,3 \
    --jobs_per_gpu ${JOBS_PER_GPU} \
    --skip_existing \
    --status_path '${ROOT}/status_scafcond_${TAG:-public}${GTPTS:+_gtpts$GTPTS}.json' \
    --controller_log_path '${ROOT}/controller_scafcond_${TAG:-public}${GTPTS:+_gtpts$GTPTS}.log'
"
