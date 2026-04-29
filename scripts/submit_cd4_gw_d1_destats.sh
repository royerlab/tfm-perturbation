#!/bin/bash
# Submit CD4 GW D1 DE-stats benchmark: published DESeq2 log_fc as targets,
# co-expression PCA sourced from D1 NTC pseudobulk.
# 7 models x 1 donor x 5 folds = 35 jobs
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
TRAIN=experiments/scripts/train.py
SPLITS="data.split_id=0,1,2,3,4"
PROJECT="logger.project=cd4gw_d1_destats"

# Override dataset so data/split/degs paths resolve to cd4_gw_d1_destats
D1_DESTATS="data.dataset=cd4_gw_d1_destats data.degs_cache_dir=/hpc/projects/icd.fast.ops/multpert/presage/data/cd4_gw_d1_destats/degs"

NAME="hydra.launcher.name"
# Models using NTC-pseudobulk co-expression + perturb-seq modalities
COEX='+model.use_coexpression_embedding=true model.coexpression_source=ntc_controls'

$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT $D1_DESTATS $NAME=cd4gw_mean_d1_destats &
sleep 2
$PYTHON $TRAIN --config-name bootstrap_error_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT $D1_DESTATS $NAME=cd4gw_bootstrap_d1_destats &
sleep 2
$PYTHON $TRAIN --config-name presage_cd4_gw_d1_topmod_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D1_DESTATS $NAME=cd4gw_presage_d1_destats hydra.launcher.timeout_min=2160 &
sleep 2
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT $D1_DESTATS $NAME=cd4gw_scgpt_d1_destats hydra.launcher.mem_gb=256 &
sleep 2
$PYTHON $TRAIN --config-name sclambda_cd4_gw_d1 --multirun launcher=slurm $SPLITS $PROJECT $D1_DESTATS $NAME=cd4gw_sclambda_d1_destats &
sleep 2
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D1_DESTATS $NAME=cd4gw_catboost_d1_destats $COEX &
sleep 2
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D1_DESTATS $NAME=cd4gw_tabicl_d1_destats $COEX &
sleep 2
$PYTHON $TRAIN --config-name tabpfn_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D1_DESTATS $NAME=cd4gw_tabpfn_d1_destats $COEX &

wait
echo "35 jobs submitted. Monitor with: squeue -u \$USER"
