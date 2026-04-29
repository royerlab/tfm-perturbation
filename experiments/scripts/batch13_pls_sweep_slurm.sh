#!/bin/bash
# Batch 13: PLS + CCA Cross-Decomposition Sweep via Hydra multirun + SLURM
# 20 experiments: 2 cross_decomp x 5 y_pca values x 2 scale_genes settings

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py
CONFIG=tabicl_multiview_nadig_jurkat

$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    model.x_decomposition=nmf \
    model.x_pca_n_components=448 \
    model.scale_representation=true \
    model.cross_decomposition=pls,cca \
    model.tabicl_regressor.outlier_threshold=3.5 \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.n_estimators=16 \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.y_pca_n_components=40,60,80,100,120 \
    model.scale_genes=false,true
