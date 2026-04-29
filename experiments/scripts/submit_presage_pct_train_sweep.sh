#!/bin/bash
# PRESAGE pct_train sweep — fixes the failed presage invocations from
# submit_pct_train_sweep_all.sh. PRESAGE's model base yaml doesn't
# declare pct_train, so Hydra's struct check rejects `model.pct_train=...`.
# Use `+model.pct_train=...` to append the key instead.
#
# 5 datasets × 5 folds × 3 pct_train = 75 SLURM jobs.
set -euo pipefail
export SCIPY_ARRAY_API=1
PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py

DATASETS=(
    nadig_hepg2
    nadig_jurkat
    replogle_k562_essential_unfiltered
    replogle_k562_gw
    replogle_rpe1_essential_unfiltered
)

for DS in "${DATASETS[@]}"; do
    CONFIG="presage_${DS}"
    echo "Submitting: $CONFIG"
    $PYTHON $SCRIPT --config-name "$CONFIG" \
        --multirun \
        launcher=slurm \
        logger.project=pct_train_sweep \
        data.split_id=0,1,2,3,4 \
        +model.pct_train=0.25,0.5,0.75 \
        +model.pct_train_seed=42 &
    sleep 5
done

echo "All 5 PRESAGE configs backgrounded; waiting for dispatch..."
wait
echo "Done. Expected: 5 configs x 15 sub-jobs = 75 PRESAGE jobs."
