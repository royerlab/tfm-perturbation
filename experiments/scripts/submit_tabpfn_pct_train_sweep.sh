#!/bin/bash
# Fill in TabPFN curves on Figure 5 (data efficiency).
#
# Existing pct_train_sweep/ has TabICL, PRESAGE, CatBoost runs at
# pct_train in {0.25, 0.5, 0.75} across 5 datasets x 5 folds. The
# pct_train=1.0 anchors are already present in tabicl-presage-perturb-seq/
# (tabpfn_multiview_*_perturbseq runs), so we only need the <1.0 points.
#
# 5 configs x 5 folds x 3 pct_train = 75 SLURM jobs.
#
# Matches the existing TabICL sweep protocol: non-perturbseq (7-modality)
# variant, logger.project=pct_train_sweep, pct_train_seed=42.
#
# Override n_estimators=16 to match the existing non-perturbseq TabPFN
# pct_train=1.0 anchors in presage_final/ (the yaml currently says 8; all
# 5 archived runs used 16). Keeps the TabPFN curve internally consistent
# with its own pct=1.0 endpoint.
#
# Override x_pca_n_components=32 to match the archived TabICL/PRESAGE/
# CatBoost sweep runs (2026-03-22/23) already in pct_train_sweep/. The
# current yaml says 64, but the existing Figure-5 curves were generated
# at 32; matching it is required for a fair TFM-vs-TFM comparison.
# Original 75 x_pca=64 runs have been moved to pct_train_sweep_x64_backup/.
#
# Usage: bash experiments/scripts/submit_tabpfn_pct_train_sweep.sh
set -euo pipefail

export SCIPY_ARRAY_API=1

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py

CONFIGS=(
    tabpfn_multiview_nadig_hepg2
    tabpfn_multiview_nadig_jurkat
    tabpfn_multiview_replogle_k562_essential_unfiltered
    tabpfn_multiview_replogle_k562_gw
    tabpfn_multiview_replogle_rpe1_essential_unfiltered
)

for CONFIG in "${CONFIGS[@]}"; do
    echo "Submitting: $CONFIG"
    $PYTHON $SCRIPT --config-name "$CONFIG" \
        --multirun \
        launcher=slurm \
        logger.project=pct_train_sweep \
        data.split_id=0,1,2,3,4 \
        model.pct_train=0.25,0.5,0.75 \
        model.pct_train_seed=42 \
        model.tabpfn_regressor.n_estimators=16 \
        model.x_pca_n_components=32 &
    sleep 5
done

echo "All configs submitted, waiting for SLURM dispatches..."
wait
echo "Done. Expected: 5 configs x 15 sub-jobs = 75 jobs in pct_train_sweep/."
