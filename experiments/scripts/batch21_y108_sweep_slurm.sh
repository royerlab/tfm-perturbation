#!/bin/bash
# Batch 21: Exploit second non-monotonic peak at y=108 (val_mse=0.6708!)
# Pattern: y=92(0.686), y=96(0.691), y=100(0.700), y=104(0.703), y=108(0.671!!)
# Sweep: fine y_pca grid around 108, plus explore higher y_pca for third peak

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
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.n_estimators=16 \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.y_pca_n_components=104,106,108,110,112,116,120,124,128 \
    model.tabicl_regressor.outlier_threshold=3.0,3.25,3.5
