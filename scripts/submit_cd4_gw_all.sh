#!/bin/bash
# Submit all CD4 GW benchmark models (6 models x 2 donors x 5 folds = 60 jobs)
# NOTE: bootstrap_error excluded — incompatible with pseudobulk (1 row/pert) data
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
TRAIN=experiments/scripts/train.py
SPLITS="data.split_id=0,1,2,3,4"

# Mean baseline
$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d1 --multirun launcher=slurm $SPLITS
$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d2 --multirun launcher=slurm $SPLITS

# PRESAGE +perturbseq
$PYTHON $TRAIN --config-name presage_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS
$PYTHON $TRAIN --config-name presage_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS

# scLAMBDA
$PYTHON $TRAIN --config-name sclambda_cd4_gw_d1 --multirun launcher=slurm $SPLITS
$PYTHON $TRAIN --config-name sclambda_cd4_gw_d2 --multirun launcher=slurm $SPLITS

# scGPT (256GB memory)
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d1 --multirun launcher=slurm $SPLITS hydra.launcher.mem_gb=256
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d2 --multirun launcher=slurm $SPLITS hydra.launcher.mem_gb=256

# TabICL +perturbseq
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS

# CatBoost +perturbseq
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS

echo "All 60 jobs submitted. Monitor with: squeue -u \$USER"
