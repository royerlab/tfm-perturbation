#!/bin/bash
# k562_gw with 512GB memory
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
cd /hpc/mydata/giovanni.palla/repos/ops_multi_modal

SLURM="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=300 hydra.launcher.cpus_per_task=16 hydra.launcher.mem_gb=512 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"
COMMON="logger.enabled=false data.split_id=0"
K562GW="tabicl_multiview_replogle_k562_gw"
PCA_BASE="model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.norm_methods=robust"

echo "=== k562_gw 512GB baseline top_mod ==="
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM $COMMON \
  logger.project=tabicl_v4_k562gw_512g \
  2>&1 | tail -5 &
sleep 5

echo "=== k562_gw 512GB baseline fine_tune ==="
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM $COMMON \
  modality=fine_tuning \
  logger.project=tabicl_v4_k562gw_ft_512g \
  2>&1 | tail -5 &
sleep 5

echo "=== k562_gw 512GB PCA bestcfg ==="
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM $COMMON \
  logger.project=tabicl_v4_k562gw_bestcfg_512g \
  $PCA_BASE \
  2>&1 | tail -5 &
sleep 5

echo "=== k562_gw 512GB y_pca sweep ==="
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM $COMMON \
  logger.project=tabicl_v4_k562gw_ypca_512g \
  $PCA_BASE \
  model.y_pca_n_components=32,48,64,96 \
  2>&1 | tail -5 &
sleep 5

echo "=== k562_gw 512GB concat ==="
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$K562GW" \
  $SLURM $COMMON \
  logger.project=tabicl_v4_k562gw_concat_512g \
  $PCA_BASE \
  model.concat_modality_features=true \
  2>&1 | tail -5 &

wait
echo "=== ALL k562_gw 512GB jobs submitted ==="
