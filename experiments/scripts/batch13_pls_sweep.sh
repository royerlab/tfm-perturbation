#!/bin/bash
# Batch 13: PLS + CCA Cross-Decomposition Sweep (experiments 174-193)
# Tests PLS/CCA with y_pca (=components) in {40,60,80,100,120} x scale_genes={false,true}
# Base config: 5-mod best (x=nmf, x_pca=448, scale_rep=true,
#   outlier=3.5, feat_shuffle=none, norm=robust, n_estimators=16, remove esm+stringdb_med)

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py
CONFIG=tabicl_multiview_nadig_jurkat

BASE_OVERRIDES=(
    "model.x_decomposition=nmf"
    "model.x_pca_n_components=448"
    "model.scale_representation=true"
    "model.tabicl_regressor.outlier_threshold=3.5"
    "model.tabicl_regressor.feat_shuffle_method=none"
    "model.tabicl_regressor.norm_methods=robust"
    "model.tabicl_regressor.n_estimators=16"
    "~model.modality_pickle_paths.esm_gene2esm"
    "~model.modality_pickle_paths.stringdb_human_medium"
)

# Experiment matrix: (cross_decomposition, y_pca, scale_genes)
# 174-178: pls, scale_genes=false, y_pca=40,60,80,100,120
# 179-183: pls, scale_genes=true, y_pca=40,60,80,100,120
# 184-188: cca, scale_genes=false, y_pca=40,60,80,100,120
# 189-193: cca, scale_genes=true, y_pca=40,60,80,100,120

CONFIGS=(
    "pls 40 false"
    "pls 60 false"
    "pls 80 false"
    "pls 100 false"
    "pls 120 false"
    "pls 40 true"
    "pls 60 true"
    "pls 80 true"
    "pls 100 true"
    "pls 120 true"
    "cca 40 false"
    "cca 60 false"
    "cca 80 false"
    "cca 100 false"
    "cca 120 false"
    "cca 40 true"
    "cca 60 true"
    "cca 80 true"
    "cca 100 true"
    "cca 120 true"
)

for i in "${!CONFIGS[@]}"; do
    read -r cd ypca sg <<< "${CONFIGS[$i]}"
    exp_id=$((174 + i))
    echo "=== Experiment $exp_id: cross_decomposition=$cd y_pca=$ypca scale_genes=$sg ==="
    $PYTHON $SCRIPT \
        --config-name $CONFIG \
        "${BASE_OVERRIDES[@]}" \
        "model.cross_decomposition=$cd" \
        "model.y_pca_n_components=$ypca" \
        "model.scale_genes=$sg" \
        "logger.name=batch13_exp${exp_id}_${cd}_y${ypca}_sg${sg}"
done
