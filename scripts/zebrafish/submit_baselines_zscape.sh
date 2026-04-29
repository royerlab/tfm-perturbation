#!/bin/bash
# Submit all baseline models on zscape zebrafish data (5-fold CV)
# 5 models x 5 folds = 25 jobs
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=scripts/zebrafish/train_baselines_zscape.py

SPLITS_DIR=${SPLITS_DIR:-/hpc/projects/icd.fast.ops/multpert/zscape/cv_splits}
RESULTS_BASE=${RESULTS_BASE:-/hpc/projects/icd.fast.ops/multpert/zscape/results}
echo "SPLITS_DIR=${SPLITS_DIR}"
echo "RESULTS_BASE=${RESULTS_BASE}"

MODELS_DEFAULT="mean bootstrap catboost tabicl tabpfn catboost_mv tabicl_mv tabpfn_mv"
MODELS=${MODELS:-$MODELS_DEFAULT}

n_jobs=0
for MODEL in $MODELS; do
  case $MODEL in
    mean|bootstrap|catboost_mv)  PARTITION=cpu; GRES=""; CPUS=4; MEM=32G; TIME=00:30:00 ;;
    catboost|tabicl|tabpfn|tabicl_mv|tabpfn_mv)  PARTITION=gpu; GRES="--gres=gpu:1"; CPUS=8; MEM=64G; TIME=02:00:00 ;;
    *) echo "Unknown model $MODEL"; exit 1 ;;
  esac
  for FOLD in 0 1 2 3 4; do
    OUTPUT=${RESULTS_BASE}/${MODEL}
    mkdir -p "${OUTPUT}"
    sbatch --job-name=${MODEL}_f${FOLD} \
      --partition=${PARTITION} ${GRES} \
      --cpus-per-task=${CPUS} \
      --mem=${MEM} \
      --time=${TIME} \
      --output="${OUTPUT}/slurm_fold_${FOLD}_%j.log" \
      --wrap "$PYTHON $SCRIPT --model $MODEL --fold $FOLD --splits-dir $SPLITS_DIR --output-dir $OUTPUT"
    n_jobs=$((n_jobs + 1))
    sleep 1
  done
done

echo "Submitted ${n_jobs} baseline jobs. Monitor with: squeue -u \$USER"
