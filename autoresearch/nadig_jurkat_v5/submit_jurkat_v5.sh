#!/bin/bash
# nadig_jurkat Autoresearch v5: Deep Dive Campaign
# ~85 SLURM jobs focused exclusively on nadig_jurkat
# Building on v4 where jurkat was hardest to improve (-2.7% best)
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
cd /hpc/mydata/giovanni.palla/repos/ops_multi_modal

SLURM="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=120 hydra.launcher.cpus_per_task=8 hydra.launcher.mem_gb=64 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"
COMMON="logger.enabled=false data.split_id=0"
CFG="tabicl_multiview_nadig_jurkat"

# v4 Best PCA settings
PCA_BEST="model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=robust"

# ============================================================================
# BATCH A: Global Fusion + y_pca Sweep (7 jobs)
# Gap: global fusion (best at 0.7423) was tested at default y_pca=128.
# fusion_ypca experiments in v4 used ridge_stacking, NOT global.
# ============================================================================
echo "=== BATCH A: Global Fusion + y_pca Sweep ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_global_ypca_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  model.y_pca_n_components=16,24,32,48,64,80,96 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH B: Lasso Stacking + Alpha Sweep (10 jobs)
# Lasso never tested for jurkat. L1 sparsity may zero out noisy modalities.
# Also sweep alpha for ridge (only default alpha=1.0 was tested).
# ============================================================================
echo "=== BATCH B: Lasso + Alpha Sweep ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_lasso_alpha_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=lasso_stacking \
  model.stacking_alpha=0.01,0.1,0.5,1.0,5.0 \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_ridge_alpha_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=ridge_stacking \
  model.stacking_alpha=0.01,0.1,0.5,5.0,10.0 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH C: High n_estimators + Fusion (8 jobs)
# More ensemble members with global fusion.
# ============================================================================
echo "=== BATCH C: High n_estimators + Fusion ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_nest_global_jurkat \
  model.scale_representation=true model.scale_genes=false \
  model.tabicl_regressor.feat_shuffle_method=none \
  model.tabicl_regressor.outlier_threshold=3.5 \
  model.tabicl_regressor.norm_methods=robust \
  model.fusion_weighting_mode=global \
  model.tabicl_regressor.n_estimators=24,32,48,64 \
  2>&1 | tail -3 &
sleep 3

# Control: same n_estimators without fusion
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_nest_nofusion_jurkat \
  model.scale_representation=true model.scale_genes=false \
  model.tabicl_regressor.feat_shuffle_method=none \
  model.tabicl_regressor.outlier_threshold=3.5 \
  model.tabicl_regressor.norm_methods=robust \
  model.fusion_weighting_mode=none \
  model.tabicl_regressor.n_estimators=24,32,48,64 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH D: Modality Leave-One-Out (7 jobs)
# Drop each modality to find which ones help vs hurt jurkat.
# Uses modality config files created in experiments/configs/modality/loo_*.yaml
# ============================================================================
echo "=== BATCH D: Modality Leave-One-Out ==="

for MOD in loo_no_dinov3 loo_no_funk loo_no_biogpt loo_no_esm loo_no_strmed loo_no_strhigh loo_no_crispr; do
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v5_${MOD}_jurkat \
    $PCA_BEST \
    model.fusion_weighting_mode=global \
    modality=$MOD \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== Batch D done (leave-one-out) ==="

# ============================================================================
# BATCH E: Curated Modality Subsets (10 jobs)
# Biology-informed subsets using modality config files.
# ============================================================================
echo "=== BATCH E: Curated Modality Subsets ==="

for MOD in subset_pathway subset_functional subset_prottext subset_best3a subset_best3b subset_best5 top_plus_genept top_plus_pertcat top_no_strmed; do
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v5_${MOD}_jurkat \
    $PCA_BEST \
    model.fusion_weighting_mode=global \
    modality=$MOD \
    2>&1 | tail -3 &
  sleep 3
done

# E8: Perturb catalogue only (depmap + biogrid) — uses existing config
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_subset_pertcat_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  modality=perturb_catalogue \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch E done (modality subsets) ==="

# ============================================================================
# BATCH F: Scaling + Fusion Combinations (8 jobs)
# scale_genes=true reversal (v4 finding) combined with fusion modes.
# ============================================================================
echo "=== BATCH F: Scaling + Fusion ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_sg_global_jurkat \
  model.scale_representation=true model.scale_genes=true \
  model.tabicl_regressor.feat_shuffle_method=none \
  model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 \
  model.tabicl_regressor.norm_methods=robust \
  model.fusion_weighting_mode=global \
  model.y_pca_n_components=32,48,64,128 \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_sg_ridge_jurkat \
  model.scale_representation=true model.scale_genes=true \
  model.tabicl_regressor.feat_shuffle_method=none \
  model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 \
  model.tabicl_regressor.norm_methods=robust \
  model.fusion_weighting_mode=ridge_stacking \
  model.y_pca_n_components=32,48,64,128 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH G: Multi-Seed Robustness (4 jobs)
# Verify global fusion improvement is stable across seeds.
# ============================================================================
echo "=== BATCH G: Multi-Seed Robustness ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM \
  logger.enabled=false \
  logger.project=tabicl_v5_multiseed_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  data.split_id=0 \
  seed=0,1,2,3 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH H: Combined Best Kitchen Sink (12 jobs)
# Stack all individually-helpful params.
# ============================================================================
echo "=== BATCH H: Kitchen Sink Combos ==="

# H1-H6: Global fusion combos
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_kitchen_global_jurkat \
  model.scale_representation=true model.scale_genes=false \
  model.fusion_weighting_mode=global \
  model.tabicl_regressor.outlier_threshold=3.0 \
  model.tabicl_regressor.norm_methods=robust \
  model.tabicl_regressor.feat_shuffle_method=none \
  model.y_pca_n_components=32 \
  model.tabicl_regressor.n_estimators=24,32,48 \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_kitchen_global_v2_jurkat \
  model.scale_representation=true model.scale_genes=false \
  model.fusion_weighting_mode=global \
  model.tabicl_regressor.outlier_threshold=3.0 \
  model.tabicl_regressor.norm_methods=robust \
  model.tabicl_regressor.feat_shuffle_method=latin \
  model.y_pca_n_components=32,48 \
  model.tabicl_regressor.n_estimators=24,32 \
  2>&1 | tail -3 &
sleep 3

# H3: global + scale_genes=true + low y_pca
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_kitchen_global_sg_jurkat \
  model.scale_representation=true model.scale_genes=true \
  model.fusion_weighting_mode=global \
  model.tabicl_regressor.outlier_threshold=3.0 \
  model.tabicl_regressor.norm_methods=robust \
  model.tabicl_regressor.feat_shuffle_method=none \
  model.y_pca_n_components=32,48 \
  model.tabicl_regressor.n_estimators=24,32 \
  2>&1 | tail -3 &
sleep 3

# H4-H6: Same but ridge_stacking with optimal alpha
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_kitchen_ridge_jurkat \
  model.scale_representation=true model.scale_genes=false \
  model.fusion_weighting_mode=ridge_stacking \
  model.stacking_alpha=0.1 \
  model.tabicl_regressor.outlier_threshold=3.0 \
  model.tabicl_regressor.norm_methods=robust \
  model.tabicl_regressor.feat_shuffle_method=none \
  model.y_pca_n_components=32,48 \
  model.tabicl_regressor.n_estimators=24,32 \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch H done (kitchen sink) ==="

# ============================================================================
# BATCH I: Aggressive PCA Reduction (8 jobs)
# Very low dimensionality if jurkat signal is concentrated.
# ============================================================================
echo "=== BATCH I: Aggressive PCA Reduction ==="

# Low x_pca with global fusion
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_lowxpca_global_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  model.x_pca_n_components=16,32,48,64 \
  2>&1 | tail -3 &
sleep 3

# Extremely low y_pca with global fusion
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_lowypca_global_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  model.y_pca_n_components=8,12 \
  2>&1 | tail -3 &
sleep 3

# Combined low x_pca + low y_pca
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_lowboth_global_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  model.x_pca_n_components=32,64 \
  model.y_pca_n_components=32,48 \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch I done (aggressive PCA) ==="

echo ""
echo "======================================"
echo "  JURKAT v5 ALL BATCHES SUBMITTED"
echo "  ~85 SLURM jobs"
echo "======================================"
