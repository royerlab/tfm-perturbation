#!/bin/bash
# Autoresearch v4: Multi-dataset campaign on corrected data
# Usage: bash submit_v4.sh
# Working dir: main repo root

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
WORKDIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
cd "$WORKDIR"

# Common SLURM settings
SLURM_OPTS="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=120 hydra.launcher.cpus_per_task=8 hydra.launcher.mem_gb=64 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"

# Common experiment settings (disable wandb)
COMMON="logger.enabled=false data.split_id=0"

# Dataset config names
HEPG2="tabicl_multiview_nadig_hepg2"
JURKAT="tabicl_multiview_nadig_jurkat"
K562="tabicl_multiview_replogle_k562_essential_unfiltered"
K562GW="tabicl_multiview_replogle_k562_gw"
RPE1="tabicl_multiview_replogle_rpe1_essential_unfiltered"

# NMF+ICA base settings (universal from v1-v3)
NMF_ICA="model.x_decomposition=nmf model.y_decomposition=ica model.ica_algorithm=deflation model.ica_fun=logcosh model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5"

# ============================================================================
# BATCH 1: PCA Baselines — all 5 datasets × 2 modality sets (10 jobs)
# ============================================================================
echo "=== BATCH 1: PCA Baselines ==="

# top_modalities baselines
for CFG in "$HEPG2" "$JURKAT" "$K562" "$K562GW" "$RPE1"; do
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    logger.project=tabicl_v4_baselines_topmod \
    2>&1 | tail -3 &
  sleep 3
done

# fine_tuning baselines
for CFG in "$HEPG2" "$JURKAT" "$K562" "$K562GW" "$RPE1"; do
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    modality=fine_tuning \
    logger.project=tabicl_v4_baselines_ft \
    2>&1 | tail -3 &
  sleep 3
done

wait
echo "=== Batch 1 complete (10 baseline jobs submitted) ==="

# ============================================================================
# BATCH 2: Reproduce v3 Best Configs (12 jobs)
# ============================================================================
echo "=== BATCH 2: NMF+ICA Best Configs + Fusion ==="

# hepg2: NMF+ICA y=84 norm=none (v3 best approach, both modality sets)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_nmfica_hepg2 \
  $NMF_ICA \
  model.y_pca_n_components=84 \
  model.tabicl_regressor.norm_methods=none \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  modality=fine_tuning \
  logger.project=tabicl_v4_nmfica_hepg2_ft \
  $NMF_ICA \
  model.y_pca_n_components=84 \
  model.tabicl_regressor.norm_methods=none \
  2>&1 | tail -3 &
sleep 3

# jurkat: NMF+ICA y=108 norm=robust (v3 best)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$JURKAT" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_nmfica_jurkat \
  $NMF_ICA \
  model.y_pca_n_components=108 \
  model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$JURKAT" \
  $SLURM_OPTS $COMMON \
  modality=fine_tuning \
  logger.project=tabicl_v4_nmfica_jurkat_ft \
  $NMF_ICA \
  model.y_pca_n_components=108 \
  model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -3 &
sleep 3

# rpe1: NMF+ICA y=42 norm=robust (v3 best)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_nmfica_rpe1 \
  $NMF_ICA \
  model.y_pca_n_components=42 \
  model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  modality=fine_tuning \
  logger.project=tabicl_v4_nmfica_rpe1_ft \
  $NMF_ICA \
  model.y_pca_n_components=42 \
  model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -3 &
sleep 3

# k562_essential: PCA bestcfg (NMF+ICA hurts this dataset)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_bestcfg_k562 \
  model.scale_representation=true model.scale_genes=false \
  model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=robust \
  model.y_pca_n_components=64 \
  2>&1 | tail -3 &
sleep 3

# k562_gw: try NMF+ICA with universal safe config (y=42)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_nmfica_k562gw \
  $NMF_ICA \
  model.y_pca_n_components=42 \
  model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  modality=fine_tuning \
  logger.project=tabicl_v4_nmfica_k562gw_ft \
  $NMF_ICA \
  model.y_pca_n_components=42 \
  model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -3 &
sleep 3

# Fusion modes for hepg2, rpe1, jurkat (global + ridge_stacking)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_fusion_hepg2 \
  $NMF_ICA \
  model.y_pca_n_components=84 model.tabicl_regressor.norm_methods=none \
  model.fusion_weighting_mode=global,ridge_stacking \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_fusion_rpe1 \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  model.fusion_weighting_mode=global,ridge_stacking \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch 2 complete (12 NMF+ICA/fusion jobs submitted) ==="

# ============================================================================
# BATCH 3: k562_gw Full Exploration (15 jobs)
# ============================================================================
echo "=== BATCH 3: k562_gw Exploration ==="

# y_pca sweep with NMF+ICA (10 values)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_k562gw_ypca \
  $NMF_ICA \
  model.tabicl_regressor.norm_methods=robust \
  model.y_pca_n_components=16,24,32,56,72,84,96,108,128 \
  2>&1 | tail -3 &
sleep 3

# norm_methods sweep at y=42
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_k562gw_norm \
  $NMF_ICA \
  model.y_pca_n_components=42 \
  model.tabicl_regressor.norm_methods=none,power \
  2>&1 | tail -3 &
sleep 3

# Fusion modes at y=42
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_k562gw_fusion \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  model.fusion_weighting_mode=global,ridge_stacking,variance_modulated \
  2>&1 | tail -3 &
sleep 3

# PCA y_pca sweep (in case NMF+ICA hurts like k562_essential)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_k562gw_pca_ypca \
  model.scale_representation=true model.scale_genes=false \
  model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=robust \
  model.y_pca_n_components=32,64,96 \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch 3 complete (k562_gw exploration submitted) ==="

# ============================================================================
# BATCH 4: Cross-Decomposition — PLS & CCA (NEVER TESTED) (8 jobs)
# ============================================================================
echo "=== BATCH 4: Cross-Decomposition (PLS/CCA) ==="

# PLS on hepg2, rpe1, jurkat (datasets where NMF+ICA helps)
for CFG_PROJ in "$HEPG2:hepg2" "$RPE1:rpe1" "$JURKAT:jurkat"; do
  CFG="${CFG_PROJ%%:*}"
  DS="${CFG_PROJ##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    logger.project=tabicl_v4_pls_${DS} \
    model.cross_decomposition=pls \
    model.scale_representation=true model.scale_genes=false \
    model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.outlier_threshold=3.5 \
    model.y_pca_n_components=42,84,128 \
    2>&1 | tail -3 &
  sleep 3
done

# CCA on rpe1, hepg2 (most promising datasets)
for CFG_PROJ in "$RPE1:rpe1" "$HEPG2:hepg2"; do
  CFG="${CFG_PROJ%%:*}"
  DS="${CFG_PROJ##*:}"
  $PYTHON experiments/scripts/train.py --multirun \
    --config-name "$CFG" \
    $SLURM_OPTS $COMMON \
    logger.project=tabicl_v4_cca_${DS} \
    model.cross_decomposition=cca \
    model.scale_representation=true model.scale_genes=false \
    model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.outlier_threshold=3.5 \
    model.y_pca_n_components=42,84 \
    2>&1 | tail -3 &
  sleep 3
done

# PLS on k562_gw (might help where NMF+ICA doesn't for k562-type data)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_pls_k562gw \
  model.cross_decomposition=pls \
  model.scale_representation=true model.scale_genes=false \
  model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 \
  model.y_pca_n_components=42,84,128 \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch 4 complete (PLS/CCA submitted) ==="

# ============================================================================
# BATCH 5: Advanced Hyperparameters (15 jobs)
# ============================================================================
echo "=== BATCH 5: Advanced Hyperparameters ==="

# x_pca_n_components sweep on rpe1 (most improvement-responsive dataset)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_xpca_rpe1 \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  model.x_pca_n_components=64,96,192,256,448 \
  2>&1 | tail -3 &
sleep 3

# x_pca_n_components sweep on hepg2
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_xpca_hepg2 \
  $NMF_ICA \
  model.y_pca_n_components=84 model.tabicl_regressor.norm_methods=none \
  model.x_pca_n_components=64,96,192,256,448 \
  2>&1 | tail -3 &
sleep 3

# n_estimators=32 on rpe1, hepg2, jurkat
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_nest32_rpe1 \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  model.tabicl_regressor.n_estimators=32 \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_nest32_hepg2 \
  $NMF_ICA \
  model.y_pca_n_components=84 model.tabicl_regressor.norm_methods=none \
  model.tabicl_regressor.n_estimators=32 \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$JURKAT" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_nest32_jurkat \
  $NMF_ICA \
  model.y_pca_n_components=108 model.tabicl_regressor.norm_methods=robust \
  model.tabicl_regressor.n_estimators=32 \
  2>&1 | tail -3 &
sleep 3

# ica_n_seeds=3 on rpe1 and hepg2 (multi-seed ICA ensembling)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_icaseeds_rpe1 \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  model.ica_n_seeds=3 \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_icaseeds_hepg2 \
  $NMF_ICA \
  model.y_pca_n_components=84 model.tabicl_regressor.norm_methods=none \
  model.ica_n_seeds=3 \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch 5 complete (advanced hyperparam jobs submitted) ==="

# ============================================================================
# BATCH 6: Modality Exploration (8 jobs)
# ============================================================================
echo "=== BATCH 6: Modality Exploration ==="

# all_embeddings_presage (30+ modalities) on rpe1, hepg2, jurkat
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  modality=all_embeddings_presage \
  logger.project=tabicl_v4_allmod_rpe1 \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  modality=all_embeddings_presage \
  logger.project=tabicl_v4_allmod_hepg2 \
  $NMF_ICA \
  model.y_pca_n_components=84 model.tabicl_regressor.norm_methods=none \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$JURKAT" \
  $SLURM_OPTS $COMMON \
  modality=all_embeddings_presage \
  logger.project=tabicl_v4_allmod_jurkat \
  $NMF_ICA \
  model.y_pca_n_components=108 model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  modality=all_embeddings_presage \
  logger.project=tabicl_v4_allmod_k562gw \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -3 &
sleep 3

# concat_modality_features=true on rpe1 and hepg2 (with NMF+ICA)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_concat_rpe1 \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  model.concat_modality_features=true \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_concat_hepg2 \
  $NMF_ICA \
  model.y_pca_n_components=84 model.tabicl_regressor.norm_methods=none \
  model.concat_modality_features=true \
  2>&1 | tail -3 &
sleep 3

# concat_modality_features with PCA baseline on rpe1 and hepg2
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_concat_pca_rpe1 \
  model.concat_modality_features=true \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_concat_pca_hepg2 \
  model.concat_modality_features=true \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch 6 complete (modality exploration submitted) ==="

# ============================================================================
# BATCH 7: Fine-Tuning (10 jobs)
# ============================================================================
echo "=== BATCH 7: Fine-Tuning ==="

# stacking_alpha sweep for ridge_stacking on rpe1
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_alpha_rpe1 \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  model.fusion_weighting_mode=ridge_stacking \
  model.stacking_alpha=0.01,0.1,0.5,1.0,5.0,10.0 \
  2>&1 | tail -3 &
sleep 3

# stacking_alpha sweep on hepg2
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_alpha_hepg2 \
  $NMF_ICA \
  model.y_pca_n_components=84 model.tabicl_regressor.norm_methods=none \
  model.fusion_weighting_mode=ridge_stacking \
  model.stacking_alpha=0.01,0.1,0.5,1.0,5.0,10.0 \
  2>&1 | tail -3 &
sleep 3

# ica_fun=exp on rpe1 and hepg2 (never tested)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_icaexp_rpe1 \
  model.x_decomposition=nmf model.y_decomposition=ica model.ica_algorithm=deflation \
  model.ica_fun=exp \
  model.scale_representation=true model.scale_genes=false \
  model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=robust \
  model.y_pca_n_components=42 \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_icaexp_hepg2 \
  model.x_decomposition=nmf model.y_decomposition=ica model.ica_algorithm=deflation \
  model.ica_fun=exp \
  model.scale_representation=true model.scale_genes=false \
  model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=none \
  model.y_pca_n_components=84 \
  2>&1 | tail -3 &
sleep 3

# ICA parallel algorithm (v1-v3 used deflation; parallel is default in sklearn)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_icaparallel_rpe1 \
  model.x_decomposition=nmf model.y_decomposition=ica model.ica_algorithm=parallel \
  model.ica_fun=logcosh \
  model.scale_representation=true model.scale_genes=false \
  model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=robust \
  model.y_pca_n_components=42 \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_icaparallel_hepg2 \
  model.x_decomposition=nmf model.y_decomposition=ica model.ica_algorithm=parallel \
  model.ica_fun=logcosh \
  model.scale_representation=true model.scale_genes=false \
  model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=none \
  model.y_pca_n_components=84 \
  2>&1 | tail -3 &
sleep 3

# Cross-split validation (split_id=1) for rpe1 and hepg2 best configs
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$RPE1" \
  $SLURM_OPTS $COMMON \
  data.split_id=1 \
  logger.project=tabicl_v4_crosssplit_rpe1 \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$HEPG2" \
  $SLURM_OPTS $COMMON \
  data.split_id=1 \
  logger.project=tabicl_v4_crosssplit_hepg2 \
  $NMF_ICA \
  model.y_pca_n_components=84 model.tabicl_regressor.norm_methods=none \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== Batch 7 complete (fine-tuning submitted) ==="

echo ""
echo "======================================"
echo "  ALL v4 BATCHES SUBMITTED"
echo "  Total: ~78 SLURM jobs"
echo "======================================"
