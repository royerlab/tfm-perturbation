#!/bin/bash
# Submit cellxstate_reprocessed experiments to SLURM
# 5 models × 5 folds × 2 split types = 50 total jobs
#
# Models: tabicl_multiview (frozen), catboost_multiview, presage, mean_baseline, bootstrap_error
# Splits: fold_splits.json (non-random), fold_splits_random.json (random)
# Logger project: cellxstate_reprocessed

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
REPO_DIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
SPLIT_NONRANDOM=/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits.json
SPLIT_RANDOM=/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits_random.json

cd "$REPO_DIR"

PERT_KEY=perturbation_renamed

echo "=== Submitting cellxstate_reprocessed experiments ==="
echo ""

# 1. TabICL Multiview Frozen (10 jobs: 5 folds × 2 split types)
echo "--- TabICL Multiview Frozen (10 jobs) ---"
$PYTHON experiments/scripts/train.py \
  --config-name tabicl_multiview_cellxstate \
  --multirun \
  launcher=slurm \
  modality=all_embeddings \
  logger.project=cellxstate_reprocessed \
  data.perturbation_key=$PERT_KEY \
  model.perturbation_key=$PERT_KEY \
  data.split_id=0,1,2,3,4 \
  "data.split_json_path=${SPLIT_NONRANDOM},${SPLIT_RANDOM}"

echo ""

# 2. CatBoost Multiview (10 jobs: 5 folds × 2 split types)
# Note: CatBoost multiview fusion is already implemented with modes:
#   none (equal-weight avg), ridge_stacking, lasso_stacking, global, variance_modulated
echo "--- CatBoost Multiview (10 jobs) ---"
$PYTHON experiments/scripts/train.py \
  --config-name catboost_multiview_cellxstate \
  --multirun \
  launcher=slurm \
  modality=all_embeddings \
  logger.project=cellxstate_reprocessed \
  data.perturbation_key=$PERT_KEY \
  model.perturbation_key=$PERT_KEY \
  data.split_id=0,1,2,3,4 \
  "data.split_json_path=${SPLIT_NONRANDOM},${SPLIT_RANDOM}"

echo ""

# 3. PRESAGE (10 jobs: 5 folds × 2 split types)
echo "--- PRESAGE (10 jobs) ---"
$PYTHON experiments/scripts/train.py \
  --config-name presage_cellxstate \
  --multirun \
  launcher=slurm \
  modality=all_embeddings_presage \
  logger.project=cellxstate_reprocessed \
  data.perturbation_key=$PERT_KEY \
  data.split_id=0,1,2,3,4 \
  "data.split_json_path=${SPLIT_NONRANDOM},${SPLIT_RANDOM}"

echo ""

# 4. Mean Baseline (10 jobs: 5 folds × 2 split types)
echo "--- Mean Baseline (10 jobs) ---"
$PYTHON experiments/scripts/train.py \
  --config-name mean_baseline_cellxstate \
  --multirun \
  launcher=slurm \
  logger.project=cellxstate_reprocessed \
  data.perturbation_key=$PERT_KEY \
  model.perturbation_key=$PERT_KEY \
  data.split_id=0,1,2,3,4 \
  "data.split_json_path=${SPLIT_NONRANDOM},${SPLIT_RANDOM}"

echo ""

# 5. Bootstrap Error Baseline (10 jobs: 5 folds × 2 split types)
echo "--- Bootstrap Error Baseline (10 jobs) ---"
$PYTHON experiments/scripts/train.py \
  --config-name bootstrap_error_cellxstate \
  --multirun \
  launcher=slurm \
  logger.project=cellxstate_reprocessed \
  data.perturbation_key=$PERT_KEY \
  model.perturbation_key=$PERT_KEY \
  data.split_id=0,1,2,3,4 \
  "data.split_json_path=${SPLIT_NONRANDOM},${SPLIT_RANDOM}"

echo ""
echo "=== All 50 jobs submitted ==="
