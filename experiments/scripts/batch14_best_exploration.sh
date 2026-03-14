#!/bin/bash
# Batch 14: Exploration from best config (experiment 148, val_mse=0.710181)
# Best: x=nmf,x_pca=448,y=pca,y_pca=128,sg=false,sr=true,outlier=3.5,norm=robust,n_est=16,5mod
# Tests: y_pca range, x_decomp alternatives, n_estimators, combinations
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

# Experiment list: (description, extra_overrides...)
# Tier A: Y-space components (current best y_pca=128)
# 194: y_pca=144
# 195: y_pca=160
# 196: y_pca=192

# Tier B: X decomposition alternatives (current best x=nmf)
# 197: x=pca, x_pca=448
# 198: x=ica, x_pca=448

# Tier C: TabICL ensemble size (current best n_est=16)
# 199: n_est=24
# 200: n_est=32

# Tier D: Promising combinations
# 201: y_pca=144 + n_est=24
# 202: y_pca=144 + outlier=3.0
# 203: x=pca + y_pca=144

declare -a CONFIGS
CONFIGS[0]="194|y_pca=144|model.y_pca_n_components=144"
CONFIGS[1]="195|y_pca=160|model.y_pca_n_components=160"
CONFIGS[2]="196|y_pca=192|model.y_pca_n_components=192"
CONFIGS[3]="197|x=pca|model.x_decomposition=pca"
CONFIGS[4]="198|x=ica|model.x_decomposition=ica"
CONFIGS[5]="199|n_est=24|model.tabicl_regressor.n_estimators=24"
CONFIGS[6]="200|n_est=32|model.tabicl_regressor.n_estimators=32"
CONFIGS[7]="201|y144+n_est=24|model.y_pca_n_components=144 model.tabicl_regressor.n_estimators=24"
CONFIGS[8]="202|y144+outlier=3.0|model.y_pca_n_components=144 model.tabicl_regressor.outlier_threshold=3.0"
CONFIGS[9]="203|x=pca+y144|model.x_decomposition=pca model.y_pca_n_components=144"

for entry in "${CONFIGS[@]}"; do
    IFS='|' read -r exp_id desc overrides <<< "$entry"
    echo "=== Experiment $exp_id: $desc ==="
    # shellcheck disable=SC2086
    $PYTHON $SCRIPT \
        --config-name $CONFIG \
        "${BASE_OVERRIDES[@]}" \
        $overrides \
        "logger.name=batch14_exp${exp_id}_${desc}"
done
