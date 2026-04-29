#!/bin/bash
# Rerun TabICL + TabPFN on CD4 GW D1 DE-stats with y_pca_n_components=200
# (was 128 in the original destats sweep). 2 models x 5 folds = 10 jobs.
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
TRAIN=experiments/scripts/train.py
SPLITS="data.split_id=0,1,2,3,4"
PROJECT="logger.project=cd4gw_d1_destats_ypca200"

D1_DESTATS="data.dataset=cd4_gw_d1_destats data.degs_cache_dir=/hpc/projects/icd.fast.ops/multpert/presage/data/cd4_gw_d1_destats/degs"

NAME="hydra.launcher.name"
COEX='+model.use_coexpression_embedding=true model.coexpression_source=ntc_controls'
YPCA="model.y_pca_n_components=200"

$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D1_DESTATS $NAME=cd4gw_tabicl_d1_destats_ypca200 $COEX $YPCA &
sleep 2
$PYTHON $TRAIN --config-name tabpfn_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS $PROJECT $D1_DESTATS $NAME=cd4gw_tabpfn_d1_destats_ypca200 $COEX $YPCA &

wait
echo "10 jobs submitted. Monitor with: squeue -u \$USER"
