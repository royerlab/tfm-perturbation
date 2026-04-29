#!/bin/bash
# Batch 18: Exploit logcosh y=92 breakthrough (val_mse=0.6861!)
# Non-monotonic y_pca landscape: y=84(0.706), y=88(0.710), y=92(0.686!)
# Sweep: higher y_pca with logcosh and cube × outlier_threshold

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py
CONFIG=tabicl_multiview_nadig_jurkat

# Sub-batch 18a: logcosh at higher y_pca values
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
    model.y_pca_n_components=92,96,100,104,108,112 \
    model.tabicl_regressor.outlier_threshold=3.0,3.25,3.5
