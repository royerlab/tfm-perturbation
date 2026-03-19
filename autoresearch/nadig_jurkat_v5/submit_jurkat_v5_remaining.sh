#!/bin/bash
# nadig_jurkat v5: Submit remaining batches D-I
# Batches A-C were already submitted successfully
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
cd /hpc/mydata/giovanni.palla/repos/ops_multi_modal

SLURM="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=120 hydra.launcher.cpus_per_task=8 hydra.launcher.mem_gb=64 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"
COMMON="logger.enabled=false data.split_id=0"
CFG="tabicl_multiview_nadig_jurkat"

PCA_BEST="model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=robust"

# ============================================================================
# BATCH D: Modality Leave-One-Out (7 jobs)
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
echo "=== Batch D done ==="

# ============================================================================
# BATCH E: Curated Modality Subsets (10 jobs)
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

# E8: Perturb catalogue only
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
echo "=== Batch E done ==="

# ============================================================================
# BATCH F: Scaling + Fusion Combinations (8 jobs)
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
# ============================================================================
echo "=== BATCH H: Kitchen Sink Combos ==="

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
echo "=== Batch H done ==="

# ============================================================================
# BATCH I: Aggressive PCA Reduction (8 jobs)
# ============================================================================
echo "=== BATCH I: Aggressive PCA Reduction ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_lowxpca_global_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  model.x_pca_n_components=16,32,48,64 \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5_lowypca_global_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  model.y_pca_n_components=8,12 \
  2>&1 | tail -3 &
sleep 3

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
echo "=== Batch I done ==="

echo ""
echo "======================================"
echo "  JURKAT v5 BATCHES D-I SUBMITTED"
echo "======================================"
