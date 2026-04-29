#!/bin/bash
# Figure 5 (data efficiency) rerun: TabICL, CatBoost, PRESAGE on the 5
# pseudobulk datasets using the current presage_final configs (non-perturbseq,
# 6 modalities via top_modalities.yaml — matches the TabPFN x_pca=32 rerun
# already in pct_train_sweep/).
#
# 3 models × 5 datasets × 5 folds × 3 pct_train = 225 SLURM jobs.
#
# Per-dataset yamls already set logger.project=presage_final and any dataset-
# specific memory overrides (mem_gb=512 for K562 GW, RPE1). We override
# logger.project=pct_train_sweep so outputs land in the sweep dir.
#
# Old TabICL/PRESAGE/CatBoost 5-dataset runs already moved to
# pct_train_sweep_old_backup/.
#
# Usage: bash experiments/scripts/submit_pct_train_sweep_all.sh
set -euo pipefail

export SCIPY_ARRAY_API=1

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py

DATASETS_FULL=(
    nadig_hepg2
    nadig_jurkat
    replogle_k562_essential_unfiltered
    replogle_k562_gw
    replogle_rpe1_essential_unfiltered
)
# CatBoost yamls use short dataset names
DATASETS_SHORT=(
    nadig_hepg2
    nadig_jurkat
    k562_essential
    k562_gw
    rpe1_essential
)

submit() {
    local CONFIG=$1
    echo "Submitting: $CONFIG"
    $PYTHON $SCRIPT --config-name "$CONFIG" \
        --multirun \
        launcher=slurm \
        logger.project=pct_train_sweep \
        data.split_id=0,1,2,3,4 \
        model.pct_train=0.25,0.5,0.75 \
        model.pct_train_seed=42 &
    sleep 5
}

for DS in "${DATASETS_FULL[@]}"; do
    submit "tabicl_multiview_${DS}"
    submit "presage_${DS}"
done

for DS_SHORT in "${DATASETS_SHORT[@]}"; do
    submit "catboost_topmod_${DS_SHORT}"
done

echo "All 15 multirun invocations backgrounded, waiting for SLURM dispatches..."
wait
echo "Done. Expected: 15 configs x 15 sub-jobs = 225 jobs in pct_train_sweep/."
