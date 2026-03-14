#!/bin/bash
# Batch 16: Parameter tuning on deflation+logcosh ICA best (val_mse=0.7058)
# Fixed: y_decomp=ica, ica_algo=deflation, ica_fun=logcosh, y_pca=84
# Sweep: outlier_threshold x n_estimators

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py
CONFIG=tabicl_multiview_nadig_jurkat

$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    model.x_decomposition=nmf \
    model.x_pca_n_components=448 \
    model.scale_representation=true \
    model.scale_genes=false \
    model.y_decomposition=ica \
    model.ica_algorithm=deflation \
    model.ica_fun=logcosh \
    model.y_pca_n_components=84 \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.tabicl_regressor.outlier_threshold=3.0,3.25,4.0 \
    model.tabicl_regressor.n_estimators=16,24
