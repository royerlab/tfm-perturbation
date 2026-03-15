#!/bin/bash
# Batch 25: Cross-peak ICA ensembling
# Average gene-space predictions from ICA decompositions at different y_pca peak values.
# Different from multi-seed (batch 23): each y_pca produces a fundamentally different
# ICA decomposition with different numbers of independent components.
# The 4 non-monotonic peaks (y=84, 92, 108, 124) each capture different independent
# biological programs — combining them could be complementary.
#
# Results so far (run locally):
#   25a [84,92,108,124]: MSE=0.6796 (worse than 0.6706 baseline)
#   25b [92,108]:         MSE=0.6790 (worse than 0.6706 baseline)

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py
CONFIG=tabicl_multiview_nadig_jurkat

# Common best config (using dummy split_id sweep to trigger SLURM launcher)
COMMON="\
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
    ~model.modality_pickle_paths.esm_gene2esm \
    ~model.modality_pickle_paths.stringdb_human_medium"

# 25c: Top 3 peaks
$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    $COMMON \
    model.y_pca_n_components=108 \
    'model.ica_ensemble_y_values=[92,108,124]'

# 25d: Dense around best peak (±4 around y=108)
$PYTHON $SCRIPT --config-name $CONFIG --multirun \
    launcher=slurm \
    $COMMON \
    model.y_pca_n_components=108 \
    'model.ica_ensemble_y_values=[104,108,112]'
