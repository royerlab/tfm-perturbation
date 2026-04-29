#!/bin/bash
# Remaining models for the pooled variant (Mean + TabICL already done).
# 5 models x 2 donors x 5 folds = 50 jobs. Bootstrap excluded (pooled data
# has 1 row per perturbation, so bootstrap resampling degenerates).
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
TRAIN=experiments/scripts/train.py
SPLITS="data.split_id=0,1,2,3,4"
PROJECT="logger.project=cd4_gw_final_filter_pooled"
NAME="hydra.launcher.name"
HEAVY_RES="hydra.launcher.timeout_min=2160 hydra.launcher.mem_gb=256"

# Light tabular models
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_catboost_d1 &
sleep 2
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_catboost_d2 &
sleep 2
$PYTHON $TRAIN --config-name tabpfn_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_tabpfn_d1 &
sleep 2
$PYTHON $TRAIN --config-name tabpfn_multiview_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_tabpfn_d2 &
sleep 2

# Heavy models (36h / 256GB)
$PYTHON $TRAIN --config-name presage_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_presage_d1 $HEAVY_RES &
sleep 2
$PYTHON $TRAIN --config-name presage_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_presage_d2 $HEAVY_RES &
sleep 2
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_scgpt_d1 $HEAVY_RES &
sleep 2
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d2 --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_scgpt_d2 $HEAVY_RES &
sleep 2
$PYTHON $TRAIN --config-name sclambda_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_sclambda_d1 $HEAVY_RES &
sleep 2
$PYTHON $TRAIN --config-name sclambda_cd4_gw_d2 --multirun launcher=slurm $SPLITS $PROJECT $NAME=cd4gw_sclambda_d2 $HEAVY_RES &

wait
echo "50 jobs submitted to project cd4_gw_final_filter_pooled."
