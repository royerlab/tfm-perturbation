#!/bin/bash
# Submit all baseline models on zscape zebrafish data (5-fold CV)
# 5 models x 5 folds = 25 jobs
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=scripts/zebrafish/train_baselines_zscape.py

# CPU models (mean, bootstrap) — no GPU needed
for MODEL in mean bootstrap; do
  for FOLD in 0 1 2 3 4; do
    OUTPUT=/hpc/projects/icd.fast.ops/multpert/zscape/results/${MODEL}
    mkdir -p "${OUTPUT}"
    sbatch --job-name=${MODEL}_f${FOLD} \
      --partition=cpu \
      --cpus-per-task=4 \
      --mem=32G \
      --time=00:30:00 \
      --output="${OUTPUT}/slurm_fold_${FOLD}_%j.log" \
      --wrap "$PYTHON $SCRIPT --model $MODEL --fold $FOLD"
    sleep 1
  done
done

# GPU models (catboost, tabicl, tabpfn)
for MODEL in catboost tabicl tabpfn; do
  for FOLD in 0 1 2 3 4; do
    OUTPUT=/hpc/projects/icd.fast.ops/multpert/zscape/results/${MODEL}
    mkdir -p "${OUTPUT}"
    sbatch --job-name=${MODEL}_f${FOLD} \
      --partition=gpu \
      --gres=gpu:1 \
      --cpus-per-task=8 \
      --mem=64G \
      --time=02:00:00 \
      --output="${OUTPUT}/slurm_fold_${FOLD}_%j.log" \
      --wrap "$PYTHON $SCRIPT --model $MODEL --fold $FOLD"
    sleep 1
  done
done

echo "Submitted 25 baseline jobs. Monitor with: squeue -u \$USER"
