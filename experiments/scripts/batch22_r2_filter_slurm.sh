#!/bin/bash
# Batch 22: ICA component selection by predictability (R² filtering)
# Zero out poorly-predicted ICA components and replace with training mean.
# Sweep R² threshold: 0 (baseline), 0.01, 0.05, 0.1, 0.2, 0.3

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
    model.tabicl_regressor.outlier_threshold=3.5 \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.y_pca_n_components=108 \
    model.ica_r2_threshold=0.0,0.01,0.05,0.1,0.2,0.3
