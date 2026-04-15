#!/bin/bash
# Submit CD4 GW cross-donor prediction: train on D1/D2, predict D3
# 7 models x 2 training donors x 5 folds = 70 jobs
# EXCLUDED: scLAMBDA (VAE needs many cells)
# Uses datamodule-level merge: test rows swapped from D3 at runtime
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
TRAIN=experiments/scripts/train.py
SPLITS="data.split_id=0,1,2,3,4"
PROJECT="logger.project=cd4gw_crossdonor"

# Cross-donor overrides: override dataset so data_file_path and split_json_path
# resolve to the new filtered h5ads and intersection splits via the template:
#   data_file_path: .../presage/data/${data.dataset}/perturb_processed.h5ad
#   split_json_path: .../presage/splits/${data.dataset}_random_splits/seed_*.json
D1_CROSS="data.dataset=cd4_gw_d1_pred_d3 data.test_data_file_path=/hpc/projects/icd.fast.ops/multpert/presage/data/cd4_gw_d1_pred_d3_test/perturb_processed.h5ad data.degs_cache_dir=/hpc/projects/icd.fast.ops/multpert/presage/data/cd4_gw_d1_pred_d3_test/degs"
D2_CROSS="data.dataset=cd4_gw_d2_pred_d3 data.test_data_file_path=/hpc/projects/icd.fast.ops/multpert/presage/data/cd4_gw_d2_pred_d3_test/perturb_processed.h5ad data.degs_cache_dir=/hpc/projects/icd.fast.ops/multpert/presage/data/cd4_gw_d2_pred_d3_test/degs"

# Helper: set SLURM job name from model and donor
NAME="hydra.launcher.name"
COEX='+model.use_coexpression_embedding=true'

# --- D1 → D3 ---
$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT $D1_CROSS $NAME=cd4gw_mean_d1d3 &
sleep 2
$PYTHON $TRAIN --config-name bootstrap_error_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT $D1_CROSS $NAME=cd4gw_bootstrap_d1d3 &
sleep 2
$PYTHON $TRAIN --config-name presage_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D1_CROSS $NAME=cd4gw_presage_d1d3 &
sleep 2
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT $D1_CROSS $NAME=cd4gw_scgpt_d1d3 hydra.launcher.mem_gb=256 &
sleep 2
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D1_CROSS $NAME=cd4gw_catboost_d1d3 $COEX &
sleep 2
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D1_CROSS $NAME=cd4gw_tabicl_d1d3 $COEX &
sleep 2
$PYTHON $TRAIN --config-name tabpfn_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D1_CROSS $NAME=cd4gw_tabpfn_d1d3 $COEX &
sleep 2

# --- D2 → D3 ---
$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d2 --multirun launcher=slurm $SPLITS $PROJECT $D2_CROSS $NAME=cd4gw_mean_d2d3 &
sleep 2
$PYTHON $TRAIN --config-name bootstrap_error_cd4_gw_d2 --multirun launcher=slurm $SPLITS $PROJECT $D2_CROSS $NAME=cd4gw_bootstrap_d2d3 &
sleep 2
$PYTHON $TRAIN --config-name presage_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D2_CROSS $NAME=cd4gw_presage_d2d3 &
sleep 2
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d2 --multirun launcher=slurm $SPLITS $PROJECT $D2_CROSS $NAME=cd4gw_scgpt_d2d3 hydra.launcher.mem_gb=256 &
sleep 2
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D2_CROSS $NAME=cd4gw_catboost_d2d3 $COEX &
sleep 2
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D2_CROSS $NAME=cd4gw_tabicl_d2d3 $COEX &
sleep 2
$PYTHON $TRAIN --config-name tabpfn_multiview_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D2_CROSS $NAME=cd4gw_tabpfn_d2d3 $COEX &

wait
echo "All 70 jobs submitted. Monitor with: squeue -u \$USER"
