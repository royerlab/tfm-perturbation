#!/bin/bash

#SBATCH --job-name=contrastive_vi
#SBATCH --output=contrastive_vi_%j.out
#SBATCH --error=contrastive_vi_%j.err
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --mem=128G
#SBATCH --ntasks=1
#SBATCH --partition=interactive
#SBATCH --gpus=1

/hpc/mydata/giovanni.palla/venv/py312/bin/jupyter nbconvert \
    --to notebook \
    --execute \
    --ExecutePreprocessor.timeout=-1 \
    --output contrastive_vi_cellxstate_executed.ipynb \
    /hpc/mydata/giovanni.palla/repos/ops_multi_modal/notebooks/contrastive_vi_cellxstate.ipynb
