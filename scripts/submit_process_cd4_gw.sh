#!/bin/bash
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
OUT_DIR=/hpc/projects/icd.fast.ops/multpert/cd4_gw/singlecell

mkdir -p "$OUT_DIR"

sbatch \
    --job-name="cd4_gw_process" \
    --partition=cpu \
    --cpus-per-task=8 \
    --mem=512G \
    --time=12:00:00 \
    --output="$OUT_DIR/slurm_%j.out" \
    --error="$OUT_DIR/slurm_%j.err" \
    --wrap="
source /hpc/mydata/giovanni.palla/venv/py312/bin/activate
$PYTHON /hpc/mydata/giovanni.palla/repos/ops_multi_modal/scripts/process_cd4_gw_singlecell.py
"

echo "Submitted CD4 GW single-cell processing job"
