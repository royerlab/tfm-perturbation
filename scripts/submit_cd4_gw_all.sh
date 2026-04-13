#!/bin/bash
# Submit CD4 GW final benchmark (7 models x 2 donors x 5 folds = 70 jobs)
# EXCLUDED: scLAMBDA (VAE needs many cells)
# Data: guide-level pseudobulk, log-normalized. Models aggregate guides → genes internally.
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
TRAIN=experiments/scripts/train.py
SPLITS="data.split_id=0,1,2,3,4"
PROJECT="logger.project=cd4gw_final"

$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT &
sleep 2
$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d2 --multirun launcher=slurm $SPLITS $PROJECT &
sleep 2
$PYTHON $TRAIN --config-name presage_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT &
sleep 2
$PYTHON $TRAIN --config-name presage_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT &
sleep 2
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT hydra.launcher.mem_gb=256 &
sleep 2
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d2 --multirun launcher=slurm $SPLITS $PROJECT hydra.launcher.mem_gb=256 &
sleep 2
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT &
sleep 2
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT &
sleep 2
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT &
sleep 2
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT &
sleep 2
$PYTHON $TRAIN --config-name bootstrap_error_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT &
sleep 2
$PYTHON $TRAIN --config-name bootstrap_error_cd4_gw_d2 --multirun launcher=slurm $SPLITS $PROJECT &
sleep 2
$PYTHON $TRAIN --config-name tabpfn_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT &
sleep 2
$PYTHON $TRAIN --config-name tabpfn_multiview_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT &

wait
echo "All 70 jobs submitted. Monitor with: squeue -u \$USER"
