#!/bin/bash
# Batch 14: Exploration from best config via Hydra multirun + SLURM
# Split into sub-batches because each experiment has different override sets

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py
CONFIG=tabicl_multiview_nadig_jurkat

# Sub-batch 14a: Y-space components sweep (y_pca=144,160,192)
echo "=== Sub-batch 14a: Y-PCA components ==="
$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    model.x_decomposition=nmf \
    model.x_pca_n_components=448 \
    model.scale_representation=true \
    model.scale_genes=false \
    model.tabicl_regressor.outlier_threshold=3.5 \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.n_estimators=16 \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.y_pca_n_components=144,160,192

# Sub-batch 14b: X decomposition alternatives
echo "=== Sub-batch 14b: X decomposition ==="
$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    model.x_pca_n_components=448 \
    model.scale_representation=true \
    model.scale_genes=false \
    model.tabicl_regressor.outlier_threshold=3.5 \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.n_estimators=16 \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.x_decomposition=pca,ica

# Sub-batch 14c: n_estimators sweep
echo "=== Sub-batch 14c: n_estimators ==="
$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    model.x_decomposition=nmf \
    model.x_pca_n_components=448 \
    model.scale_representation=true \
    model.scale_genes=false \
    model.tabicl_regressor.outlier_threshold=3.5 \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.tabicl_regressor.n_estimators=24,32

# Sub-batch 14d: Promising combinations (y_pca=144 as base)
echo "=== Sub-batch 14d: y_pca=144 combinations ==="
$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    model.x_pca_n_components=448 \
    model.scale_representation=true \
    model.scale_genes=false \
    model.y_pca_n_components=144 \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.x_decomposition=nmf,pca \
    model.tabicl_regressor.n_estimators=16,24 \
    model.tabicl_regressor.outlier_threshold=3.0,3.5
