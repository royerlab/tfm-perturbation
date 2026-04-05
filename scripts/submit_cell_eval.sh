#!/usr/bin/env bash
# Submit cell-eval benchmark as a SLURM job.
# Evaluates STACK, TabICL-CellMatch, CatBoost-CellMatch across 3 donors x 3 cell types.
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
OUTPUT_DIR=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems/cell_eval
PROFILE="${1:-full}"
# Pass extra args (e.g. --models STACK TabICL-pca50) after profile
shift 2>/dev/null || true
EXTRA_ARGS="$*"

cd "$(dirname "$0")/.."

mkdir -p "$OUTPUT_DIR"

sbatch \
    --job-name="cell_eval_benchmark" \
    --partition=cpu \
    --cpus-per-task=16 \
    --mem=256G \
    --time=12:00:00 \
    --output="$OUTPUT_DIR/slurm_%j.out" \
    --error="$OUTPUT_DIR/slurm_%j.err" \
    --wrap="
source /hpc/mydata/giovanni.palla/venv/py312/bin/activate
cd $(pwd)
$PYTHON scripts/run_cell_eval.py \
    --output-dir $OUTPUT_DIR \
    --profile $PROFILE \
    --num-threads 16 \
    $EXTRA_ARGS
"

echo "Submitted cell-eval benchmark (profile=$PROFILE)"
echo "Output: $OUTPUT_DIR"
