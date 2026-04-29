#!/bin/bash
# Submit y-PCA ablation experiments to SLURM
# Compare y_decomposition=pca (128 components) vs y_decomposition=none (raw gene expr)
# Uses perturbseq-only modalities, concat mode, x_pca=32
#
# Phase 1: jurkat only (2 jobs) — quick validation
# Phase 2: all 5 datasets (10 jobs) — full campaign
#
# Metric of interest: val/test paper_relative_mse_top20de
# WandB project: tabicl-ypca-ablation

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
REPO_DIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal

cd "$REPO_DIR"

PHASE="${1:-1}"

echo "=== y-PCA Ablation Campaign (Phase $PHASE) ==="
echo ""

if [ "$PHASE" = "1" ]; then
  # Phase 1: jurkat only, split 0 (2 SLURM jobs: pca vs none)
  echo "--- Phase 1: nadig_jurkat (2 jobs: pca vs none) ---"
  $PYTHON experiments/scripts/train.py \
    --config-name tabicl_ypca_ablation_jurkat \
    --multirun \
    launcher=slurm \
    model.y_decomposition=pca,none

elif [ "$PHASE" = "2" ]; then
  # Phase 2: all 5 datasets, split 0 (10 SLURM jobs)
  echo "--- Phase 2: all datasets (10 jobs: 5 datasets × 2 conditions) ---"
  echo ""

  echo "  nadig_jurkat (2 jobs)"
  $PYTHON experiments/scripts/train.py \
    --config-name tabicl_ypca_ablation_jurkat \
    --multirun \
    launcher=slurm \
    model.y_decomposition=pca,none

  echo ""
  echo "  nadig_hepg2 (2 jobs)"
  $PYTHON experiments/scripts/train.py \
    --config-name tabicl_ypca_ablation_hepg2 \
    --multirun \
    launcher=slurm \
    model.y_decomposition=pca,none

  echo ""
  echo "  replogle_k562_gw (2 jobs)"
  $PYTHON experiments/scripts/train.py \
    --config-name tabicl_ypca_ablation_k562_gw \
    --multirun \
    launcher=slurm \
    model.y_decomposition=pca,none

  echo ""
  echo "  replogle_k562_essential_unfiltered (2 jobs)"
  $PYTHON experiments/scripts/train.py \
    --config-name tabicl_ypca_ablation_k562_essential \
    --multirun \
    launcher=slurm \
    model.y_decomposition=pca,none

  echo ""
  echo "  replogle_rpe1_essential_unfiltered (2 jobs)"
  $PYTHON experiments/scripts/train.py \
    --config-name tabicl_ypca_ablation_rpe1_essential \
    --multirun \
    launcher=slurm \
    model.y_decomposition=pca,none

else
  echo "Usage: $0 [1|2]"
  echo "  1 = Phase 1 (jurkat only, 2 jobs)"
  echo "  2 = Phase 2 (all 5 datasets, 10 jobs)"
  exit 1
fi

echo ""
echo "=== Jobs submitted. Check WandB project: tabicl-ypca-ablation ==="
