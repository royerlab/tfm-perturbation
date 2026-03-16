#!/bin/bash
# Batch 15: Refine deflation+logcosh ICA (new best from batch 12, val_mse=0.7058)
# Best: y_decomposition=ica, ica_algorithm=deflation, ica_fun=logcosh, y_pca=84
# Base: x=nmf, x_pca=448, sg=false, sr=true, outlier=3.5, norm=robust, n_est=16, 5mod

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py
CONFIG=tabicl_multiview_nadig_jurkat

# Sub-batch 15a: Fine-tune y_pca around 84
echo "=== Sub-batch 15a: y_pca fine-tuning ==="
$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    model.x_decomposition=nmf \
    model.x_pca_n_components=448 \
    model.scale_representation=true \
    model.scale_genes=false \
    model.y_decomposition=ica \
    model.ica_algorithm=deflation \
    model.ica_fun=logcosh \
    model.tabicl_regressor.outlier_threshold=3.5 \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.n_estimators=16 \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.y_pca_n_components=72,76,80,84,88,92,96
