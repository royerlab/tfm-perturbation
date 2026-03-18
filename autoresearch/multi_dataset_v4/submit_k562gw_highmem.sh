#!/bin/bash
# Resubmit k562_gw experiments with higher memory (128GB instead of 64GB)
# Both baselines OOM'd at 64GB - genome-wide dataset is much larger

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
WORKDIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
cd "$WORKDIR"

# Higher memory SLURM settings for k562_gw
SLURM_OPTS="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=180 hydra.launcher.cpus_per_task=8 hydra.launcher.mem_gb=128 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"
COMMON="logger.enabled=false data.split_id=0"
K562GW="tabicl_multiview_replogle_k562_gw"
NMF_ICA="model.x_decomposition=nmf model.y_decomposition=ica model.ica_algorithm=deflation model.ica_fun=logcosh model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5"

echo "=== k562_gw Baselines (128GB mem) ==="

# top_modalities baseline
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_baselines_topmod_k562gw \
  2>&1 | tail -5 &
sleep 3

# fine_tuning baseline
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  modality=fine_tuning \
  logger.project=tabicl_v4_baselines_ft_k562gw \
  2>&1 | tail -5 &
sleep 3

wait
echo "=== k562_gw baselines submitted ==="

echo "=== k562_gw NMF+ICA ==="

# NMF+ICA y=42 robust (safe universal config)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_nmfica_k562gw_hm \
  $NMF_ICA \
  model.y_pca_n_components=42 \
  model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -5 &
sleep 3

# NMF+ICA y_pca sweep
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_k562gw_ypca_hm \
  $NMF_ICA \
  model.tabicl_regressor.norm_methods=robust \
  model.y_pca_n_components=16,24,32,56,72,84,96,108,128 \
  2>&1 | tail -5 &
sleep 3

# norm_methods sweep
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_k562gw_norm_hm \
  $NMF_ICA \
  model.y_pca_n_components=42 \
  model.tabicl_regressor.norm_methods=none,power \
  2>&1 | tail -5 &
sleep 3

# Fusion modes
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_k562gw_fusion_hm \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  model.fusion_weighting_mode=global,ridge_stacking,variance_modulated \
  2>&1 | tail -5 &
sleep 3

# PLS cross-decomposition
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  logger.project=tabicl_v4_pls_k562gw_hm \
  model.cross_decomposition=pls \
  model.scale_representation=true model.scale_genes=false \
  model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 \
  model.y_pca_n_components=42,84,128 \
  2>&1 | tail -5 &
sleep 3

# all_embeddings_presage
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM_OPTS $COMMON \
  modality=all_embeddings_presage \
  logger.project=tabicl_v4_allmod_k562gw_hm \
  $NMF_ICA \
  model.y_pca_n_components=42 model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -5 &
sleep 3

wait
echo "=== ALL k562_gw jobs submitted (128GB mem) ==="
