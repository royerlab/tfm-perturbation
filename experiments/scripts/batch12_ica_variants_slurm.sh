#!/bin/bash
# Batch 12: ICA Algorithm Variant Sweep via Hydra multirun + SLURM
# 10 experiments: 5 (algo,fun) combos x 2 y_pca values (84,88)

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
    model.tabicl_regressor.outlier_threshold=3.5 \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.n_estimators=16 \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.y_decomposition=ica \
    model.ica_algorithm=deflation,parallel \
    model.ica_fun=logcosh,exp,cube \
    model.y_pca_n_components=84,88
