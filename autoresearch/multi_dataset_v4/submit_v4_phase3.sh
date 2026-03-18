#!/bin/bash
# v4 Phase 3: Fine-tuning best configs + cross-validation
# Based on Phase 2 findings: concat+xpca for rpe1, concat+ypca for k562,
# PCA+fusion for hepg2/jurkat, and broader PCA component sweeps
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
cd /hpc/mydata/giovanni.palla/repos/ops_multi_modal

SLURM="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=120 hydra.launcher.cpus_per_task=8 hydra.launcher.mem_gb=64 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"
SLURM_HM="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=300 hydra.launcher.cpus_per_task=16 hydra.launcher.mem_gb=512 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"
COMMON="logger.enabled=false data.split_id=0"

HEPG2="tabicl_multiview_nadig_hepg2"
JURKAT="tabicl_multiview_nadig_jurkat"
K562="tabicl_multiview_replogle_k562_essential_unfiltered"
K562GW="tabicl_multiview_replogle_k562_gw"
RPE1="tabicl_multiview_replogle_rpe1_essential_unfiltered"

PCA_BEST="model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=robust"

# ============================================================================
# BATCH A: Fine x_pca sweep for concat (rpe1 best was x_pca=64)
# Sweep broader range including up to 128
# ============================================================================
echo "=== BATCH A: concat + x_pca fine sweep ==="

# rpe1: best was x_pca=64. Sweep 32-128 finely
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_xpca_fine_rpe1 \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.x_pca_n_components=32,48,56,72,80,96,112,128 \
  2>&1 | tail -3 &
sleep 3

# hepg2: concat was +2% val but best test. Try x_pca sweep to find sweet spot
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_xpca_fine_hepg2 \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.x_pca_n_components=32,48,64,80,96,112,128 \
  2>&1 | tail -3 &
sleep 3

# k562: concat was great. Try x_pca sweep
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_xpca_fine_k562 \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.x_pca_n_components=32,48,64,80,96,112,128 \
  2>&1 | tail -3 &
sleep 3

# jurkat: concat not yet tested with x_pca
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$JURKAT" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_xpca_fine_jurkat \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.x_pca_n_components=32,48,64,80,96,112,128 \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch A done ==="

# ============================================================================
# BATCH B: Fine y_pca sweep for concat (broader range up to 128)
# k562 best was y_pca=16, but haven't tested full range with concat
# ============================================================================
echo "=== BATCH B: concat + y_pca broader sweep ==="

# rpe1: concat + y_pca (Phase 2 tested 16,32,48,64,96 — add 8,24,80,112,128)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_ypca_ext_rpe1 \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.y_pca_n_components=8,24,80,112,128 \
  2>&1 | tail -3 &
sleep 3

# k562: fine sweep around best y=16 (try very low values)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_ypca_ext_k562 \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.y_pca_n_components=4,8,12,20,24,80,112,128 \
  2>&1 | tail -3 &
sleep 3

# hepg2: concat + y_pca broader
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_ypca_ext_hepg2 \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.y_pca_n_components=8,16,24,32,48,80,112,128 \
  2>&1 | tail -3 &
sleep 3

# jurkat: concat + y_pca (never tested)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$JURKAT" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_ypca_ext_jurkat \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.y_pca_n_components=8,16,24,32,48,64,80,112,128 \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch B done ==="

# ============================================================================
# BATCH C: concat + x_pca AND y_pca combined (best of both)
# Phase 2 found x_pca=64 helps rpe1 and y_pca=16 helps k562.
# Now try combining both at once.
# ============================================================================
echo "=== BATCH C: concat + x_pca + y_pca combined ==="

# rpe1: concat + x_pca=64 + y_pca sweep
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_xy_rpe1 \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.x_pca_n_components=64 \
  model.y_pca_n_components=16,32,48,64,96,128 \
  2>&1 | tail -3 &
sleep 3

# rpe1: concat + x_pca=48 + y_pca sweep (x=48 might be even better)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_xy48_rpe1 \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.x_pca_n_components=48 \
  model.y_pca_n_components=16,32,48,64,96,128 \
  2>&1 | tail -3 &
sleep 3

# k562: concat + y_pca=16 + x_pca sweep
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_xy_k562 \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.y_pca_n_components=16 \
  model.x_pca_n_components=32,48,64,80,96,128 \
  2>&1 | tail -3 &
sleep 3

# hepg2: concat + x_pca=64 + y_pca sweep
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_concat_xy_hepg2 \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.x_pca_n_components=64 \
  model.y_pca_n_components=16,32,48,64,96,128 \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch C done ==="

# ============================================================================
# BATCH D: PCA+fusion fine-tuning (hepg2 best was ridge_stacking)
# Broader y_pca sweep with fusion, and alpha tuning
# ============================================================================
echo "=== BATCH D: PCA+fusion fine-tuning ==="

# hepg2: ridge_stacking + broader y_pca (best was ~32-64)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_fusion_ypca_hepg2 \
  $PCA_BEST \
  model.fusion_weighting_mode=ridge_stacking \
  model.y_pca_n_components=16,24,28,36,40,44,48,52,56,72,80,96,112,128 \
  2>&1 | tail -3 &
sleep 3

# jurkat: global fusion + y_pca sweep
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$JURKAT" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_fusion_ypca_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  model.y_pca_n_components=16,24,32,48,64,80,96,112,128 \
  2>&1 | tail -3 &
sleep 3

# k562: fusion + y_pca (fusion was -2.3% in Phase 2)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_fusion_ypca_k562 \
  $PCA_BEST \
  model.fusion_weighting_mode=ridge_stacking \
  model.y_pca_n_components=16,24,32,48,64,80,96,128 \
  2>&1 | tail -3 &
sleep 3

# hepg2: ridge_stacking alpha fine-tune at best y_pca
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p3_fusion_alpha_hepg2 \
  $PCA_BEST \
  model.fusion_weighting_mode=ridge_stacking \
  model.y_pca_n_components=48 \
  model.stacking_alpha=0.001,0.01,0.05,0.1,0.5,1.0,5.0,10.0 \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch D done ==="

# ============================================================================
# BATCH E: Cross-split validation of best configs
# Run split_id=1,2 on the winning configs to confirm robustness
# ============================================================================
echo "=== BATCH E: Cross-split validation ==="

for SPLIT in 1 2; do
  # rpe1 best: concat + x_pca=64
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$RPE1" \
    $SLURM $COMMON \
    data.split_id=$SPLIT \
    logger.project=tabicl_v4p3_xval_concat_rpe1_s${SPLIT} \
    $PCA_BEST \
    model.concat_modality_features=true \
    model.x_pca_n_components=64 \
    2>&1 | tail -3 &
  sleep 3

  # hepg2 best: PCA + ridge_stacking + y_pca=48
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$HEPG2" \
    $SLURM $COMMON \
    data.split_id=$SPLIT \
    logger.project=tabicl_v4p3_xval_fusion_hepg2_s${SPLIT} \
    $PCA_BEST \
    model.fusion_weighting_mode=ridge_stacking \
    model.y_pca_n_components=48 \
    2>&1 | tail -3 &
  sleep 3

  # k562 best: concat + y_pca=16
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$K562" \
    $SLURM $COMMON \
    data.split_id=$SPLIT \
    logger.project=tabicl_v4p3_xval_concat_k562_s${SPLIT} \
    $PCA_BEST \
    model.concat_modality_features=true \
    model.y_pca_n_components=16 \
    2>&1 | tail -3 &
  sleep 3

  # jurkat best: PCA + global fusion
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$JURKAT" \
    $SLURM $COMMON \
    data.split_id=$SPLIT \
    logger.project=tabicl_v4p3_xval_fusion_jurkat_s${SPLIT} \
    $PCA_BEST \
    model.fusion_weighting_mode=global \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== Batch E done ==="

# ============================================================================
# BATCH F: k562_gw Phase 3 (512GB) — fine-tune concat
# ============================================================================
echo "=== BATCH F: k562_gw concat fine-tuning (512GB) ==="

# concat + x_pca sweep (never tested on k562_gw)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_HM $COMMON \
  logger.project=tabicl_v4p3_concat_xpca_k562gw \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.x_pca_n_components=32,48,64,96 \
  2>&1 | tail -3 &
sleep 5

# concat + y_pca fine sweep around best (y=32 was best)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_HM $COMMON \
  logger.project=tabicl_v4p3_concat_ypca_fine_k562gw \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.y_pca_n_components=8,16,24 \
  2>&1 | tail -3 &
sleep 5

# concat + x_pca=64 + y_pca=32 combined
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_HM $COMMON \
  logger.project=tabicl_v4p3_concat_xy_k562gw \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.x_pca_n_components=64 \
  model.y_pca_n_components=16,32,48 \
  2>&1 | tail -3 &
sleep 5

wait
echo "=== Batch F done ==="

# ============================================================================
# BATCH G: Non-concat PCA component sweeps up to 128 (user request)
# Broader sweeps for plain PCA (no concat, no fusion)
# ============================================================================
echo "=== BATCH G: Broader PCA component sweeps ==="

# y_pca up to 128 for all datasets
for CFG_DS in "$HEPG2:hepg2" "$JURKAT:jurkat" "$K562:k562" "$RPE1:rpe1"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p3_ypca_broad_${DS} \
    $PCA_BEST \
    model.y_pca_n_components=8,12,16,20,24,28,112,128 \
    2>&1 | tail -3 &
  sleep 3
done

# x_pca broader sweep
for CFG_DS in "$HEPG2:hepg2" "$JURKAT:jurkat" "$K562:k562" "$RPE1:rpe1"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p3_xpca_broad_${DS} \
    $PCA_BEST \
    model.x_pca_n_components=32,48,80,112 \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== Batch G done ==="

echo ""
echo "======================================"
echo "  v4 PHASE 3 ALL BATCHES SUBMITTED"
echo "  ~150 SLURM jobs"
echo "======================================"
