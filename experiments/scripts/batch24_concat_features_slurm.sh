#!/bin/bash
# Batch 24: Per-modality NMF concatenation
# Instead of separate TabICL per modality + fusion, concatenate NMF scores
# from all modalities into one feature vector → single TabICL.
# Sweep x_pca (per-modality rank) and y_pca.

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py
CONFIG=tabicl_multiview_nadig_jurkat

# 24a: Sweep per-modality NMF rank with best Y config
$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    model.concat_modality_features=true \
    model.x_decomposition=nmf \
    model.x_pca_n_components=64,128,256,448 \
    model.scale_representation=true \
    model.scale_genes=false \
    model.y_decomposition=ica \
    model.ica_algorithm=deflation \
    model.ica_fun=logcosh \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.outlier_threshold=3.5 \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.y_pca_n_components=108

# 24b: Sweep y_pca with best concat x_pca (try 128 and 256)
$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    model.concat_modality_features=true \
    model.x_decomposition=nmf \
    model.x_pca_n_components=128,256 \
    model.scale_representation=true \
    model.scale_genes=false \
    model.y_decomposition=ica \
    model.ica_algorithm=deflation \
    model.ica_fun=logcosh \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.outlier_threshold=3.5 \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.y_pca_n_components=64,80,92,108,128
