#!/bin/bash
# I01_00: Pi3X finetune on the h15_3m root with ggpt payload conditioning —
# the full-budget default-config run (upstream Pi3X loss incl. conf term,
# H17 data, H17 strict scaffold filters, normal loss on the clean-GT tier,
# bf16 like upstream). Also the MASTER script the I02 ablation arms delegate
# to via env overrides: OUT MAX_STEPS BATCH_TOKENS CONF_WEIGHT LR GT_PROB
# SFM_RESID_GATE BAD_SFM_FALLBACK FREEZE P_DEPTH P_RAY P_POSE BF16.
#
# Budget (steps, matched to the Pow3R run this compares against —
# H17_15 -> H17_07/H17_01: MAX_TRAIN_UPDATES=540000 x global batch 8 pairs
# = 4.32M sample draws): at bf16 + batch_tokens 30000 Pi3X consumes
# ~33 samples/step global (35.1 measured pre-tail-batches; drop_last=False
# tails lower the average), so MAX_STEPS=123000 = ~4.06M draws — ~6% under
# the exact Pow3R match, accepted (Frano) to keep the block batching simple.
# ~3.7-4 days = ~9 chunks of 12 h. Runs ALONGSIDE the I02 ablations.
#
# Deployment (H17 pattern): 12 h singleton chunks; submit the chain with e.g.
#   for i in $(seq 1 9); do sbatch scripts/slurm/I/I01/I01_00_base_4d.sh; done
# Each chunk auto-resumes from the newest checkpoint. MAX_HOURS is NOT the
# training budget — it only makes each chunk stop with a clean checkpoint
# just before the 12 h slurm kill; the run ends at MAX_STEPS.
#SBATCH --job-name=pi3x/I01_00_base_4d.002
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

TRAIN_ROOT="/capstor/scratch/cscs/fraji/datasets/mast3r_preprocessed_data/precomputed/train_epoch00_h15_3m"
SFM_DIR="/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/h15_3m_gtgeo"
OUT="${OUT:-logs/pi3x_train/I01_00_base_4d.002}"
MAX_STEPS="${MAX_STEPS:-123000}"
MAX_HOURS="${MAX_HOURS:-11.8}"   # stop before the 12h slurm kill so the final checkpoint saves cleanly
BATCH_TOKENS="${BATCH_TOKENS:-30000}"
CONF_WEIGHT="${CONF_WEIGHT:-0.05}"
LR="${LR:-1e-5}"
GT_PROB="${GT_PROB:-0.4}"
SFM_RESID_GATE="${SFM_RESID_GATE:-0.0}"
BAD_SFM_FALLBACK="${BAD_SFM_FALLBACK:-none}"
FREEZE="${FREEZE:-encoder}"
P_DEPTH="${P_DEPTH:-0.3}"
P_RAY="${P_RAY:-0.5}"
P_POSE="${P_POSE:-0.2}"
BF16="${BF16:-1}"
BF16_ARGS="--bf16"
[[ "${BF16}" == "0" ]] && BF16_ARGS="--no-bf16"
# ~50-100 RRDs over any budget: every 1000 steps for the 34k/67k arms,
# every 2000 for the 123k flagship. Each RRD = fixed probe scenes
# (progress over time) + 2 samples of the live training batch (diversity).
RRD_EVERY="${RRD_EVERY:-$(( MAX_STEPS >= 80000 ? 2000 : 1000 ))}"

mkdir -p "${OUT}"
RESUME_ARGS=()
# Resume from the newest checkpoint (last = periodic, final = clean stop).
NEWEST=$(ls -t "${OUT}"/checkpoint_last.pth "${OUT}"/checkpoint_final.pth 2>/dev/null | head -1 || true)
if [[ -n "${NEWEST}" ]]; then
  RESUME_ARGS=(--resume "${NEWEST}")
  echo "resuming from ${NEWEST}"
fi

srun --environment=nane bash -lc "
  source /users/fraji/venvs/nane/bin/activate
  set -euo pipefail
  python -m torch.distributed.run --nproc_per_node=4 --master_port=29570 \
    --module scripts.pi3x.train \
    --train_root '${TRAIN_ROOT}' \
    --sfm_dir '${SFM_DIR}' \
    --output_dir '${OUT}' \
    --batch_tokens ${BATCH_TOKENS} \
    --max_steps ${MAX_STEPS} \
    --max_hours ${MAX_HOURS} \
    --num_workers 16 \
    --gt_prob ${GT_PROB} \
    --sfm_resid_gate ${SFM_RESID_GATE} \
    --bad_sfm_fallback ${BAD_SFM_FALLBACK} \
    --freeze ${FREEZE} \
    --p_depth ${P_DEPTH} --p_ray ${P_RAY} --p_pose ${P_POSE} \
    --lr ${LR} \
    --weight_decay 0.05 \
    --warmup_steps 200 \
    --clip 10.0 \
    --conf_weight ${CONF_WEIGHT} \
    --save_every 500 \
    --log_every 50 \
    --wandb_project pi3x_train \
    --rrd_every ${RRD_EVERY} \
    --rrd_samples auto \
    ${BF16_ARGS} \
    ${RESUME_ARGS[*]:-}
"
