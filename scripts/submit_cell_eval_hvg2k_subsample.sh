#!/usr/bin/env bash
# Submit cell-eval for 2k-HVG context cell count sweep as a SLURM job.
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
OUTPUT_DIR=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems_hvg2k/cell_eval_subsample
PROFILE="${1:-full}"
shift 2>/dev/null || true
EXTRA_ARGS="$*"

cd "$(dirname "$0")/.."

mkdir -p "$OUTPUT_DIR"

sbatch \
    --job-name="cell_eval_hvg2k_subsample" \
    --partition=cpu \
    --cpus-per-task=16 \
    --mem=256G \
    --time=18:00:00 \
    --output="$OUTPUT_DIR/slurm_%j.out" \
    --error="$OUTPUT_DIR/slurm_%j.err" \
    --wrap="
source /hpc/mydata/giovanni.palla/venv/py312/bin/activate
cd $(pwd)
$PYTHON scripts/run_cell_eval_hvg2k_subsample.py \
    --output-dir $OUTPUT_DIR \
    --profile $PROFILE \
    --num-threads 16 \
    $EXTRA_ARGS
"

echo "Submitted cell-eval 2k-HVG subsample sweep (profile=$PROFILE)"
echo "Output: $OUTPUT_DIR"
