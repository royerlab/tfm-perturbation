#!/bin/bash
# v4 Phase 2: PCA-focused exploration after NMF+ICA failure on corrected data
# Focus on finding improvements with PCA decomposition

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
WORKDIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
cd "$WORKDIR"

SLURM_OPTS="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=120 hydra.launcher.cpus_per_task=8 hydra.launcher.mem_gb=64 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"
COMMON="logger.enabled=false data.split_id=0"

HEPG2="tabicl_multiview_nadig_hepg2"
JURKAT="tabicl_multiview_nadig_jurkat"
K562="tabicl_multiview_replogle_k562_essential_unfiltered"
RPE1="tabicl_multiview_replogle_rpe1_essential_unfiltered"

# PCA base: scale_rep=true, scale_genes=false, feat_shuffle=none
PCA_BASE="model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.outlier_threshold=3.5"

# ============================================================================
# BATCH A: y_pca sweep with PCA (all 4 datasets)
# ============================================================================
echo "=== PCA y_pca sweep ==="

for CFG_DS in "$HEPG2:hepg2" "$JURKAT:jurkat" "$K562:k562" "$RPE1:rpe1"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    logger.project=tabicl_v4_pca_ypca_${DS} \
    $PCA_BASE \
    model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.norm_methods=robust \
    model.y_pca_n_components=16,32,48,64,96,192,256 \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== PCA y_pca sweep submitted ==="

# ============================================================================
# BATCH B: norm_methods sweep with PCA bestcfg (all 4 datasets)
# ============================================================================
echo "=== PCA norm_methods sweep ==="

for CFG_DS in "$HEPG2:hepg2" "$JURKAT:jurkat" "$K562:k562" "$RPE1:rpe1"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    logger.project=tabicl_v4_pca_norm_${DS} \
    $PCA_BASE \
    model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.norm_methods=none,power \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== PCA norm submitted ==="

# ============================================================================
# BATCH C: n_estimators sweep with PCA (hepg2, rpe1, k562)
# ============================================================================
echo "=== n_estimators sweep ==="

for CFG_DS in "$HEPG2:hepg2" "$RPE1:rpe1" "$K562:k562"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    logger.project=tabicl_v4_pca_nest_${DS} \
    $PCA_BASE \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.n_estimators=24,32 \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== n_estimators submitted ==="

# ============================================================================
# BATCH D: x_pca_n_components sweep (hepg2, rpe1)
# ============================================================================
echo "=== x_pca sweep ==="

for CFG_DS in "$HEPG2:hepg2" "$RPE1:rpe1"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    logger.project=tabicl_v4_pca_xpca_${DS} \
    $PCA_BASE \
    model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.norm_methods=robust \
    model.x_pca_n_components=64,96,192,256,448 \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== x_pca submitted ==="

# ============================================================================
# BATCH E: scale_genes ablation (maybe it helps with PCA on corrected data)
# ============================================================================
echo "=== scale_genes ablation ==="

for CFG_DS in "$HEPG2:hepg2" "$RPE1:rpe1" "$K562:k562" "$JURKAT:jurkat"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  # scale_genes=true (opposite of bestcfg)
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    logger.project=tabicl_v4_pca_scalegenes_${DS} \
    model.scale_representation=true model.scale_genes=true \
    model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.outlier_threshold=3.5 \
    model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.norm_methods=robust \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== scale_genes submitted ==="

# ============================================================================
# BATCH F: all_embeddings_presage with PCA baseline
# ============================================================================
echo "=== all_embeddings with PCA ==="

for CFG_DS in "$HEPG2:hepg2" "$RPE1:rpe1" "$JURKAT:jurkat"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    modality=all_embeddings_presage \
    logger.project=tabicl_v4_pca_allmod_${DS} \
    $PCA_BASE \
    model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.norm_methods=robust \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== all_embeddings with PCA submitted ==="

# ============================================================================
# BATCH G: concat_modality_features with PCA bestcfg
# ============================================================================
echo "=== concat features ==="

for CFG_DS in "$HEPG2:hepg2" "$RPE1:rpe1"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    logger.project=tabicl_v4_pca_concat_${DS} \
    $PCA_BASE \
    model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.norm_methods=robust \
    model.concat_modality_features=true \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== concat features submitted ==="

# ============================================================================
# BATCH H: Cross-split validation (split_id=1,2) with PCA bestcfg
# ============================================================================
echo "=== Cross-split validation ==="

for SPLIT in 1 2; do
  for CFG_DS in "$HEPG2:hepg2" "$RPE1:rpe1" "$JURKAT:jurkat" "$K562:k562"; do
    CFG="${CFG_DS%%:*}"
    DS="${CFG_DS##*:}"
    $PYTHON experiments/scripts/train.py --multirun \
      --config-name "$CFG" \
      $SLURM_OPTS $COMMON \
      data.split_id=$SPLIT \
      logger.project=tabicl_v4_pca_crosssplit${SPLIT}_${DS} \
      $PCA_BASE \
      model.tabicl_regressor.n_estimators=16 \
      model.tabicl_regressor.norm_methods=robust \
      2>&1 | tail -3 &
    sleep 3
  done
done

wait
echo "=== Cross-split submitted ==="

# ============================================================================
# BATCH I: Outlier threshold sweep
# ============================================================================
echo "=== Outlier threshold sweep ==="

for CFG_DS in "$HEPG2:hepg2" "$RPE1:rpe1"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    logger.project=tabicl_v4_pca_outlier_${DS} \
    $PCA_BASE \
    model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.outlier_threshold=2.0,2.5,3.0,5.0 \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== Outlier threshold submitted ==="

# ============================================================================
# BATCH J: feat_shuffle ablation (latin vs none)
# ============================================================================
echo "=== feat_shuffle ablation ==="

for CFG_DS in "$HEPG2:hepg2" "$RPE1:rpe1" "$K562:k562"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    logger.project=tabicl_v4_pca_shuffle_${DS} \
    $PCA_BASE \
    model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.feat_shuffle_method=latin \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== feat_shuffle submitted ==="

echo ""
echo "======================================"
echo "  PCA EXPLORATION SUBMITTED"
echo "  ~65 additional SLURM jobs"
echo "======================================"
