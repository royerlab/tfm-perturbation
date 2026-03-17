#!/bin/bash
# Autoresearch v2: Submit experiments via Hydra + submitit_slurm
# Usage: bash submit_batch.sh
# Working dir must be the bright-owl-bawj worktree

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
WORKDIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal/.claude/worktrees/bright-owl-bawj
cd "$WORKDIR"

# Common SLURM settings
SLURM_OPTS="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=120 hydra.launcher.cpus_per_task=8 hydra.launcher.mem_gb=64 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"

# Common experiment settings (disable wandb, use v2 project name)
COMMON="logger.enabled=false data.split_id=0"

# --- BATCH 1: PCA Baselines (4 datasets) ---
echo "=== Submitting PCA Baselines ==="

# nadig_hepg2 baseline
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_nadig_hepg2 \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_baselines \
  2>&1 | tail -5 &

# replogle_k562 baseline
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_replogle_k562_essential_unfiltered \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_baselines \
  2>&1 | tail -5 &

# replogle_rpe1 baseline
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_replogle_rpe1_essential_unfiltered \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_baselines \
  2>&1 | tail -5 &

# nadig_jurkat baseline
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_nadig_jurkat \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_baselines \
  2>&1 | tail -5 &

wait
echo "=== Baselines submitted ==="

# --- BATCH 2: NMF+ICA Best Configs from v1 ---
echo "=== Submitting NMF+ICA Best Configs ==="

NMF_ICA_BASE="model.x_decomposition=nmf model.y_decomposition=ica model.ica_algorithm=deflation model.ica_fun=logcosh model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5"

# nadig_hepg2: y=84, norm=none (v1 best = 0.677)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_nadig_hepg2 \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_nmfica \
  $NMF_ICA_BASE \
  model.y_pca_n_components=84 \
  model.tabicl_regressor.norm_methods=none \
  2>&1 | tail -5 &

# replogle_rpe1: y=42, norm=robust (v1 best = 0.372)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_replogle_rpe1_essential_unfiltered \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_nmfica \
  $NMF_ICA_BASE \
  model.y_pca_n_components=42 \
  model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -5 &

# nadig_jurkat: y=108, norm=robust (v1 best = 0.671)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_nadig_jurkat \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_nmfica \
  $NMF_ICA_BASE \
  model.y_pca_n_components=108 \
  model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -5 &

# replogle_k562: PCA bestcfg y=64 (v1 best = 0.962)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_replogle_k562_essential_unfiltered \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_nmfica \
  model.scale_representation=true \
  model.scale_genes=false \
  model.tabicl_regressor.feat_shuffle_method=none \
  model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 \
  model.tabicl_regressor.norm_methods=robust \
  model.y_pca_n_components=64 \
  2>&1 | tail -5 &

wait
echo "=== NMF+ICA Best Configs submitted ==="

# --- BATCH 3: Fusion Mode Sweep (NEW - never tested in v1) ---
echo "=== Submitting Fusion Mode Sweep ==="

# nadig_hepg2: sweep fusion modes with best NMF+ICA config
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_nadig_hepg2 \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_fusion \
  $NMF_ICA_BASE \
  model.y_pca_n_components=84 \
  model.tabicl_regressor.norm_methods=none \
  model.fusion_weighting_mode=global,ridge_stacking,lasso_stacking,variance_modulated \
  2>&1 | tail -5 &

# replogle_rpe1: sweep fusion modes with best NMF+ICA config
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_replogle_rpe1_essential_unfiltered \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_fusion \
  $NMF_ICA_BASE \
  model.y_pca_n_components=42 \
  model.tabicl_regressor.norm_methods=robust \
  model.fusion_weighting_mode=global,ridge_stacking,lasso_stacking,variance_modulated \
  2>&1 | tail -5 &

# nadig_jurkat: sweep fusion modes
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_nadig_jurkat \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_fusion \
  $NMF_ICA_BASE \
  model.y_pca_n_components=108 \
  model.tabicl_regressor.norm_methods=robust \
  model.fusion_weighting_mode=global,ridge_stacking,lasso_stacking,variance_modulated \
  2>&1 | tail -5 &

wait
echo "=== Fusion Mode Sweep submitted ==="

# --- BATCH 4: Fine y_pca Sweep ---
echo "=== Submitting Fine y_pca Sweep ==="

# nadig_hepg2: fine sweep around peak y=84, with norm=none
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_nadig_hepg2 \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_ypca \
  $NMF_ICA_BASE \
  model.tabicl_regressor.norm_methods=none \
  model.y_pca_n_components=64,72,76,78,80,82,86,88,90,96 \
  2>&1 | tail -5 &

# replogle_rpe1: fine sweep around peak y=42
$PYTHON experiments/scripts/train.py --multirun \
  --config-name tabicl_multiview_replogle_rpe1_essential_unfiltered \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v2_ypca \
  $NMF_ICA_BASE \
  model.tabicl_regressor.norm_methods=robust \
  model.y_pca_n_components=32,36,38,40,42,44,46,48,52,56 \
  2>&1 | tail -5 &

wait
echo "=== Fine y_pca Sweep submitted ==="

echo "=== ALL BATCHES SUBMITTED ==="
