#!/bin/bash
# Submit Prophet training on zscape zebrafish data (5-fold CV)
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=scripts/zebrafish/train_prophet_zscape.py
CONFIG=scripts/zebrafish/prophet_config.yaml

SPLITS_DIR=${SPLITS_DIR:-/hpc/projects/icd.fast.ops/multpert/zscape/cv_splits}
RESULTS_BASE=${RESULTS_BASE:-/hpc/projects/icd.fast.ops/multpert/zscape/results}
OUTPUT=${RESULTS_BASE}/prophet
echo "SPLITS_DIR=${SPLITS_DIR}"
echo "OUTPUT=${OUTPUT}"

mkdir -p "${OUTPUT}"

for FOLD in 0 1 2 3 4; do
  sbatch --job-name=prophet_f${FOLD} \
    --partition=gpu \
    --gres=gpu:1 \
    --cpus-per-task=8 \
    --mem=64G \
    --time=04:00:00 \
    --output="${OUTPUT}/slurm_fold_${FOLD}_%j.log" \
    --wrap "$PYTHON $SCRIPT --fold $FOLD --config $CONFIG --output-dir $OUTPUT --splits-dir $SPLITS_DIR"
  sleep 1
done

echo "Submitted 5 Prophet folds. Monitor with: squeue -u \$USER"
