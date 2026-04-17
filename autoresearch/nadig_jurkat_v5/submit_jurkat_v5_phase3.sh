#!/bin/bash
# nadig_jurkat v5 Phase 3: Combine all winning strategies
# Phase 2 found: ridge_stacking + 3 mods → 0.6626 (-13.15%)
#                x_pca=64 + 3 mods → 0.6662 (-12.67%)
#                concat + x_pca=32 + 3 mods → 0.6652 (-12.81%)
# Phase 3: combine ridge + x_pca, concat + lower x_pca, cross-validate
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
cd /hpc/mydata/giovanni.palla/repos/ops_multi_modal

SLURM="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=120 hydra.launcher.cpus_per_task=8 hydra.launcher.mem_gb=64 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"
COMMON="logger.enabled=false data.split_id=0"
CFG="tabicl_multiview_nadig_jurkat"

PCA_BEST="model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=robust"

# ============================================================================
# BATCH W: Best-3b + ridge_stacking + x_pca sweep (5 jobs)
# Combine the TWO best strategies: ridge fusion + x_pca tuning
# ============================================================================
echo "=== BATCH W: Best-3b + ridge + x_pca ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p3_best3b_ridge_xpca_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.fusion_weighting_mode=ridge_stacking \
  model.stacking_alpha=0.1 \
  model.x_pca_n_components=32,48,64,96,192 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH X: Best-3b + concat + very low x_pca (5 jobs)
# Concat with x_pca=32 was 0.6652. Try even lower.
# ============================================================================
echo "=== BATCH X: Best-3b + concat + fine x_pca ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p3_best3b_concat_xpca_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.concat_modality_features=true \
  model.x_pca_n_components=8,16,24,48,96 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH Y: Best-3b + ridge + y_pca sweep (5 jobs)
# y_pca didn't help with global fusion, but might with ridge.
# ============================================================================
echo "=== BATCH Y: Best-3b + ridge + y_pca ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p3_best3b_ridge_ypca_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.fusion_weighting_mode=ridge_stacking \
  model.stacking_alpha=0.1 \
  model.y_pca_n_components=32,48,64,80,96 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH Z: Best-3b + ridge + kitchen sink (6 jobs)
# Combine ridge + x_pca + n_est + outlier
# ============================================================================
echo "=== BATCH Z: Best-3b + ridge kitchen sink ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p3_best3b_ridge_kitchen_jurkat \
  modality=subset_best3b \
  model.scale_representation=true model.scale_genes=false \
  model.fusion_weighting_mode=ridge_stacking \
  model.stacking_alpha=0.1 \
  model.tabicl_regressor.norm_methods=robust \
  model.tabicl_regressor.feat_shuffle_method=none \
  model.tabicl_regressor.outlier_threshold=3.0 \
  model.x_pca_n_components=64 \
  model.y_pca_n_components=64,96,128 \
  model.tabicl_regressor.n_estimators=16,24 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH AA: Cross-split validation of best config (3 jobs)
# Confirm ridge + 3 mods improvement is robust across splits.
# ============================================================================
echo "=== BATCH AA: Cross-split validation ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM \
  logger.enabled=false \
  logger.project=tabicl_v5p3_best3b_xval_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.fusion_weighting_mode=ridge_stacking \
  model.stacking_alpha=0.1 \
  data.split_id=1,2,3 \
  seed=42 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH AB: Pathway-only + ridge (3 jobs)
# Pathway was #2. Does ridge help it too?
# ============================================================================
echo "=== BATCH AB: Pathway + ridge ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p3_pathway_ridge_jurkat \
  $PCA_BEST \
  modality=subset_pathway \
  model.fusion_weighting_mode=ridge_stacking \
  model.stacking_alpha=0.01,0.1,1.0 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH AC: concat + pathway (3 jobs)
# Pathway-only with concat.
# ============================================================================
echo "=== BATCH AC: Pathway + concat ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p3_pathway_concat_jurkat \
  $PCA_BEST \
  modality=subset_pathway \
  model.concat_modality_features=true \
  model.x_pca_n_components=32,64,128 \
  2>&1 | tail -3 &
sleep 3

wait
echo ""
echo "======================================"
echo "  JURKAT v5 PHASE 3 ALL SUBMITTED"
echo "  ~36 SLURM jobs"
echo "======================================"
