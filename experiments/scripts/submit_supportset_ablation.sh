#!/bin/bash
# Submit Interp-Q1 support-set ablation experiments to SLURM.
# See: experiments/research_log_interp_q1_supportset.md
#
# Two arms (different wandb projects):
#   - random arm: pct_train ∈ {0.25, 0.5, 0.75}, train_selection=random, seed=42
#   - fps arm:    pct_train ∈ {0.25, 0.5, 0.75}, train_selection=fps_effect
#
# Per arm: 2 models × 3 datasets × 5 folds × 3 pcts = 90 SLURM jobs
# Total:   180 SLURM jobs
#
# Full-context (100%) baseline is NOT re-run; already logged to
# wandb project `presage_final_perturbseq`.
#
# Metric of interest: val/test paper_relative_mse_top20de, cosine sim,
# phenocopy AUROC, recall@10.

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
REPO_DIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
cd "$REPO_DIR"

ARM="${1:-both}"

CONFIGS=(
  tabpfn_multiview_nadig_hepg2_perturbseq
  tabpfn_multiview_nadig_jurkat_perturbseq
  tabpfn_multiview_replogle_rpe1_essential_unfiltered_perturbseq
  tabicl_multiview_nadig_hepg2_perturbseq
  tabicl_multiview_nadig_jurkat_perturbseq
  tabicl_multiview_replogle_rpe1_essential_unfiltered_perturbseq
)

submit_random() {
  local PROJECT=tfm_supportset_random
  echo "=== Random arm (wandb project: $PROJECT) ==="
  for CFG in "${CONFIGS[@]}"; do
    echo "--- $CFG : 3 pcts × 5 folds = 15 jobs ---"
    $PYTHON experiments/scripts/train.py \
      --config-name "$CFG" \
      --multirun \
      launcher=slurm \
      logger.project="$PROJECT" \
      data.split_id=0,1,2,3,4 \
      model.pct_train=0.25,0.5,0.75 \
      model.pct_train_seed=42 \
      model.train_selection=random
  done
}

submit_fps() {
  local PROJECT=tfm_supportset_fps
  echo "=== FPS arm (wandb project: $PROJECT) ==="
  for CFG in "${CONFIGS[@]}"; do
    echo "--- $CFG : 3 pcts × 5 folds = 15 jobs ---"
    $PYTHON experiments/scripts/train.py \
      --config-name "$CFG" \
      --multirun \
      launcher=slurm \
      logger.project="$PROJECT" \
      data.split_id=0,1,2,3,4 \
      model.pct_train=0.25,0.5,0.75 \
      model.train_selection=fps_effect
  done
}

case "$ARM" in
  random) submit_random ;;
  fps)    submit_fps ;;
  both)   submit_random; submit_fps ;;
  *)
    echo "Usage: $0 [random|fps|both]  (default: both)"
    exit 1
    ;;
esac

echo ""
echo "=== Submission complete. Monitor via:"
echo "    squeue -u \$USER"
echo "    https://czi.wandb.io/gpalla/tfm_supportset_random"
echo "    https://czi.wandb.io/gpalla/tfm_supportset_fps"
