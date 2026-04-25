#!/bin/bash
# Smoke sweep on pooled-per-pert processing: Mean + TabICL only.
# 2 models x 2 donors x 5 folds = 20 jobs. W&B project: cd4_gw_final_filter_pooled.
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
TRAIN=experiments/scripts/train.py
SPLITS="data.split_id=0,1,2,3,4"
PROJECT="logger.project=cd4_gw_final_filter_pooled"
NAME="hydra.launcher.name"

$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_mean_d1 &
sleep 2
$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d2 --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_mean_d2 &
sleep 2
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_tabicl_d1 &
sleep 2
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_tabicl_d2 &

wait
echo "20 smoke jobs submitted to project cd4_gw_final_filter_pooled."
