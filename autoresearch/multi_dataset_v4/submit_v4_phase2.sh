#!/bin/bash
# v4 Phase 2: Targeted exploration based on Phase 1 findings
# Key gaps: PCA+fusion never tested, concat underexplored, no combined configs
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

# Best PCA settings from Phase 1
PCA_BEST="model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=robust"

# ============================================================================
# BATCH A: PCA + Fusion Modes (NEVER TESTED IN v4!)
# In v2/v3 fusion gave 10-23% improvement. Only tested with NMF+ICA in v4.
# Now test with PCA — global and ridge_stacking on all 4 datasets.
# ============================================================================
echo "=== BATCH A: PCA + Fusion Modes ==="

for CFG_DS in "$HEPG2:hepg2" "$JURKAT:jurkat" "$K562:k562" "$RPE1:rpe1"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_pca_fusion_${DS} \
    $PCA_BEST \
    model.fusion_weighting_mode=global,ridge_stacking,variance_modulated \
    2>&1 | tail -3 &
  sleep 3
done

# PCA + fusion with different y_pca values (fusion might interact with y_pca)
for CFG_DS in "$RPE1:rpe1" "$HEPG2:hepg2"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_pca_fusion_ypca_${DS} \
    $PCA_BEST \
    model.fusion_weighting_mode=ridge_stacking \
    model.y_pca_n_components=32,48,64,96 \
    2>&1 | tail -3 &
  sleep 3
done

# PCA + fusion with stacking_alpha tuning
for CFG_DS in "$RPE1:rpe1" "$HEPG2:hepg2"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_pca_fusion_alpha_${DS} \
    $PCA_BEST \
    model.fusion_weighting_mode=ridge_stacking \
    model.stacking_alpha=0.01,0.1,1.0,10.0 \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== Batch A done (PCA fusion) ==="

# ============================================================================
# BATCH B: Combined Best Config ("kitchen sink")
# Stack all individually-helpful settings together.
# Phase 1 improvements were small but potentially additive.
# ============================================================================
echo "=== BATCH B: Combined Best Config ==="

# Combined: y_pca=48 + n_estimators=24 + feat_shuffle=latin + outlier=3.0 + norm=robust
COMBINED="model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=latin model.tabicl_regressor.n_estimators=24 model.tabicl_regressor.outlier_threshold=3.0 model.tabicl_regressor.norm_methods=robust"

for CFG_DS in "$HEPG2:hepg2:64" "$JURKAT:jurkat:48" "$K562:k562:48" "$RPE1:rpe1:48"; do
  CFG="${CFG_DS%%:*}"
  REST="${CFG_DS#*:}"
  DS="${REST%%:*}"
  YPCA="${REST##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_combined_${DS} \
    $COMBINED \
    model.y_pca_n_components=$YPCA \
    2>&1 | tail -3 &
  sleep 3
done

# Combined with scale_genes=true (helped in isolation)
COMBINED_SG="model.scale_representation=true model.scale_genes=true model.tabicl_regressor.feat_shuffle_method=latin model.tabicl_regressor.n_estimators=24 model.tabicl_regressor.outlier_threshold=3.0 model.tabicl_regressor.norm_methods=robust"

for CFG_DS in "$HEPG2:hepg2:64" "$JURKAT:jurkat:48" "$K562:k562:48" "$RPE1:rpe1:48"; do
  CFG="${CFG_DS%%:*}"
  REST="${CFG_DS#*:}"
  DS="${REST%%:*}"
  YPCA="${REST##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_combined_sg_${DS} \
    $COMBINED_SG \
    model.y_pca_n_components=$YPCA \
    2>&1 | tail -3 &
  sleep 3
done

# Combined with n_estimators=32 (more ensemble members)
for CFG_DS in "$RPE1:rpe1:48" "$HEPG2:hepg2:64"; do
  CFG="${CFG_DS%%:*}"
  REST="${CFG_DS#*:}"
  DS="${REST%%:*}"
  YPCA="${REST##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_combined_n32_${DS} \
    model.scale_representation=true model.scale_genes=false \
    model.tabicl_regressor.feat_shuffle_method=latin \
    model.tabicl_regressor.n_estimators=32 \
    model.tabicl_regressor.outlier_threshold=3.0 \
    model.tabicl_regressor.norm_methods=robust \
    model.y_pca_n_components=$YPCA \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== Batch B done (combined configs) ==="

# ============================================================================
# BATCH C: concat Deep Dive
# concat_modality_features is the biggest win. Explore it thoroughly.
# ============================================================================
echo "=== BATCH C: concat Deep Dive ==="

# concat on jurkat and k562_essential (never tested!)
for CFG_DS in "$JURKAT:jurkat" "$K562:k562"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_concat_${DS} \
    $PCA_BEST \
    model.concat_modality_features=true \
    2>&1 | tail -3 &
  sleep 3
done

# concat + y_pca sweep (concat was always tested with default y_pca=128)
for CFG_DS in "$RPE1:rpe1" "$HEPG2:hepg2" "$JURKAT:jurkat" "$K562:k562"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_concat_ypca_${DS} \
    $PCA_BEST \
    model.concat_modality_features=true \
    model.y_pca_n_components=16,32,48,64,96 \
    2>&1 | tail -3 &
  sleep 3
done

# concat + n_estimators=24,32 for all datasets
for CFG_DS in "$RPE1:rpe1" "$HEPG2:hepg2" "$JURKAT:jurkat" "$K562:k562"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_concat_nest_${DS} \
    $PCA_BEST \
    model.concat_modality_features=true \
    model.tabicl_regressor.n_estimators=24,32 \
    2>&1 | tail -3 &
  sleep 3
done

# concat + fine_tuning modalities (only tested with top_modalities so far)
for CFG_DS in "$RPE1:rpe1" "$HEPG2:hepg2" "$JURKAT:jurkat"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    modality=fine_tuning \
    logger.project=tabicl_v4p2_concat_ft_${DS} \
    $PCA_BEST \
    model.concat_modality_features=true \
    2>&1 | tail -3 &
  sleep 3
done

# concat + all_embeddings_presage (more mods might help in concat mode)
for CFG_DS in "$RPE1:rpe1" "$HEPG2:hepg2"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    modality=all_embeddings_presage \
    logger.project=tabicl_v4p2_concat_allmod_${DS} \
    $PCA_BEST \
    model.concat_modality_features=true \
    2>&1 | tail -3 &
  sleep 3
done

# concat + scale_genes=true (helped individually, might help concat too)
for CFG_DS in "$RPE1:rpe1" "$HEPG2:hepg2"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_concat_sg_${DS} \
    model.scale_representation=true model.scale_genes=true \
    model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=robust \
    model.concat_modality_features=true \
    2>&1 | tail -3 &
  sleep 3
done

# concat + x_pca sweep (concat creates larger feature vector, x_pca matters more)
for CFG_DS in "$RPE1:rpe1" "$HEPG2:hepg2"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_concat_xpca_${DS} \
    $PCA_BEST \
    model.concat_modality_features=true \
    model.x_pca_n_components=64,96,192,256 \
    2>&1 | tail -3 &
  sleep 3
done

# concat "combined best": stack y_pca + n_est=24 + latin + outlier=3.0
for CFG_DS in "$RPE1:rpe1:48" "$HEPG2:hepg2:64"; do
  CFG="${CFG_DS%%:*}"
  REST="${CFG_DS#*:}"
  DS="${REST%%:*}"
  YPCA="${REST##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_concat_combined_${DS} \
    model.scale_representation=true model.scale_genes=false \
    model.tabicl_regressor.feat_shuffle_method=latin \
    model.tabicl_regressor.n_estimators=24 \
    model.tabicl_regressor.outlier_threshold=3.0 \
    model.tabicl_regressor.norm_methods=robust \
    model.concat_modality_features=true \
    model.y_pca_n_components=$YPCA \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== Batch C done (concat deep dive) ==="

# ============================================================================
# BATCH D: Fine y_pca Sweeps Around Optima
# Phase 1 tested coarse grid. Now fine-sweep around the best regions.
# ============================================================================
echo "=== BATCH D: Fine y_pca Sweeps ==="

# rpe1: Phase 1 best around y=32-48
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p2_fine_ypca_rpe1 \
  $PCA_BEST \
  model.y_pca_n_components=24,28,36,40,44,52,56 \
  2>&1 | tail -3 &
sleep 3

# hepg2: Phase 1 best around y=48-96
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p2_fine_ypca_hepg2 \
  $PCA_BEST \
  model.y_pca_n_components=40,52,56,60,72,80,88 \
  2>&1 | tail -3 &
sleep 3

# jurkat: Phase 1 best around y=32-48
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$JURKAT" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p2_fine_ypca_jurkat \
  $PCA_BEST \
  model.y_pca_n_components=24,28,36,40,44,52,56 \
  2>&1 | tail -3 &
sleep 3

# k562: Phase 1 best around y=48-64
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562" \
  $SLURM $COMMON \
  logger.project=tabicl_v4p2_fine_ypca_k562 \
  $PCA_BEST \
  model.y_pca_n_components=36,40,44,52,56,60,72 \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch D done (fine y_pca) ==="

# ============================================================================
# BATCH E: k562_gw concat combinations (512GB memory)
# concat is the ONLY thing that helps k562_gw. Explore it further.
# ============================================================================
echo "=== BATCH E: k562_gw concat combos (512GB) ==="

# concat + y_pca sweep
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_HM $COMMON \
  logger.project=tabicl_v4p2_concat_ypca_k562gw \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.y_pca_n_components=32,48,64,96 \
  2>&1 | tail -3 &
sleep 5

# concat + n_estimators
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_HM $COMMON \
  logger.project=tabicl_v4p2_concat_nest_k562gw \
  $PCA_BEST \
  model.concat_modality_features=true \
  model.tabicl_regressor.n_estimators=24,32 \
  2>&1 | tail -3 &
sleep 5

# concat + fine_tuning modalities
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_HM $COMMON \
  modality=fine_tuning \
  logger.project=tabicl_v4p2_concat_ft_k562gw \
  $PCA_BEST \
  model.concat_modality_features=true \
  2>&1 | tail -3 &
sleep 5

# PCA + fusion (non-concat) on k562_gw
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_HM $COMMON \
  logger.project=tabicl_v4p2_pca_fusion_k562gw \
  $PCA_BEST \
  model.fusion_weighting_mode=global,ridge_stacking \
  2>&1 | tail -3 &
sleep 5

wait
echo "=== Batch E done (k562_gw) ==="

# ============================================================================
# BATCH F: norm_methods with concat (power normalization might work differently)
# ============================================================================
echo "=== BATCH F: concat + norm sweep ==="

for CFG_DS in "$RPE1:rpe1" "$HEPG2:hepg2"; do
  CFG="${CFG_DS%%:*}"
  DS="${CFG_DS##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM $COMMON \
    logger.project=tabicl_v4p2_concat_norm_${DS} \
    model.scale_representation=true model.scale_genes=false \
    model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.outlier_threshold=3.5 \
    model.concat_modality_features=true \
    model.tabicl_regressor.norm_methods=none,power \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== Batch F done (concat + norm) ==="

echo ""
echo "======================================"
echo "  v4 PHASE 2 ALL BATCHES SUBMITTED"
echo "  ~95 SLURM jobs"
echo "======================================"
