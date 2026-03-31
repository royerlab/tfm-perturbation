#!/bin/bash
# Batch 12: ICA Algorithm Variant Sweep (experiments 164-173)
# Tests deflation/parallel x logcosh/exp/cube for y_pca=84 and y_pca=88
# Base config: 5-mod best (x=nmf, x_pca=448, scale_rep=true, scale_genes=false,
#   outlier=3.5, feat_shuffle=none, norm=robust, n_estimators=16, remove esm+stringdb_med)

set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py
CONFIG=tabicl_multiview_nadig_jurkat

BASE_OVERRIDES=(
    "model.x_decomposition=nmf"
    "model.x_pca_n_components=448"
    "model.scale_representation=true"
    "model.scale_genes=false"
    "model.tabicl_regressor.outlier_threshold=3.5"
    "model.tabicl_regressor.feat_shuffle_method=none"
    "model.tabicl_regressor.norm_methods=robust"
    "model.tabicl_regressor.n_estimators=16"
    "~model.modality_pickle_paths.esm_gene2esm"
    "~model.modality_pickle_paths.stringdb_human_medium"
)

# Experiment matrix: (ica_algorithm, ica_fun, y_pca)
# 164: deflation, logcosh, 84
# 165: deflation, logcosh, 88
# 166: parallel, exp, 84
# 167: parallel, exp, 88
# 168: parallel, cube, 84
# 169: parallel, cube, 88
# 170: deflation, exp, 84
# 171: deflation, exp, 88
# 172: deflation, cube, 84
# 173: deflation, cube, 88

CONFIGS=(
    "deflation logcosh 84"
    "deflation logcosh 88"
    "parallel exp 84"
    "parallel exp 88"
    "parallel cube 84"
    "parallel cube 88"
    "deflation exp 84"
    "deflation exp 88"
    "deflation cube 84"
    "deflation cube 88"
)

for i in "${!CONFIGS[@]}"; do
    read -r algo fun ypca <<< "${CONFIGS[$i]}"
    exp_id=$((164 + i))
    echo "=== Experiment $exp_id: ica_algorithm=$algo ica_fun=$fun y_pca=$ypca ==="
    $PYTHON $SCRIPT \
        --config-name $CONFIG \
        "${BASE_OVERRIDES[@]}" \
        "model.y_decomposition=ica" \
        "model.y_pca_n_components=$ypca" \
        "model.ica_algorithm=$algo" \
        "model.ica_fun=$fun" \
        "logger.name=batch12_exp${exp_id}_${algo}_${fun}_y${ypca}"
done
