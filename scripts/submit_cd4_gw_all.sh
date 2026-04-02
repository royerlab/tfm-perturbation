#!/bin/bash
# Submit CD4 GW benchmark models (5 models x 2 donors x 5 folds = 50 jobs)
# EXCLUDED: bootstrap_error (needs cell-level resampling), scLAMBDA (VAE needs many cells)
# Data: guide-level pseudobulk, log-normalized. Models aggregate guides → genes internally.
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
TRAIN=experiments/scripts/train.py
SPLITS="data.split_id=0,1,2,3,4"

$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d1 --multirun launcher=slurm $SPLITS &
sleep 2
$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d2 --multirun launcher=slurm $SPLITS &
sleep 2
$PYTHON $TRAIN --config-name presage_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS &
sleep 2
$PYTHON $TRAIN --config-name presage_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS &
sleep 2
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d1 --multirun launcher=slurm $SPLITS hydra.launcher.mem_gb=256 &
sleep 2
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d2 --multirun launcher=slurm $SPLITS hydra.launcher.mem_gb=256 &
sleep 2
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS &
sleep 2
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS &
sleep 2
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS &
sleep 2
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS &

wait
echo "All 50 jobs submitted. Monitor with: squeue -u \$USER"
