#!/bin/bash
# Batch 20: New directions from best config (deflation+logcosh y=92, val_mse=0.686)
# 20a: Try 7 modalities (add back esm + stringdb_medium) with best ICA config
# 20b: Higher n_estimators (32, 48) with best config
# 20c: ICA for X decomposition instead of NMF

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py
CONFIG=tabicl_multiview_nadig_jurkat

# Common base for all: deflation ICA
# Note: for 20a (7 modalities), we DON'T remove esm/stringdb
# For 20b/20c, we DO remove them as usual

$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    model.x_decomposition=nmf \
    model.x_pca_n_components=448 \
    model.scale_representation=true \
    model.scale_genes=false \
    model.y_decomposition=ica \
    model.ica_algorithm=deflation \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.outlier_threshold=3.5 \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    'model.ica_fun=logcosh,cube' \
    'model.y_pca_n_components=88,92' \
    'model.tabicl_regressor.n_estimators=32,48'
