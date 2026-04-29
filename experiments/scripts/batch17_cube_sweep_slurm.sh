#!/bin/bash
# Batch 17: Exploit deflation+cube ICA breakthrough (val_mse=0.6893 at y=88)
# Previous best: deflation+logcosh y=84 → 0.7058
# New best: deflation+cube y=88 → 0.6893 (2.3% improvement!)
# Sweep: y_pca_n_components × outlier_threshold with cube function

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
    model.ica_fun=cube \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.n_estimators=16 \
    '~model.modality_pickle_paths.esm_gene2esm' \
    '~model.modality_pickle_paths.stringdb_human_medium' \
    model.y_pca_n_components=80,84,88,92,96,100 \
    model.tabicl_regressor.outlier_threshold=3.0,3.25,3.5
