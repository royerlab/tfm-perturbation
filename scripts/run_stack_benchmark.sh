#!/usr/bin/env bash
# Run STACK predictions for all donors in the full OpenProblems dataset.
# Expects prepare_openproblems_benchmark.py to have been run first.
set -euo pipefail

CKPT=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/tutorial-pred-model/bc_large_aligned.ckpt
GENES=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/tutorial-pred-model/basecount_1000per_15000max.pkl
DATA_DIR=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full
OUTPUT_ROOT=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems
STACK_BIN=/hpc/mydata/giovanni.palla/venv/py312/bin/stack-generation

# Auto-detect donor files
DONORS=()
for f in "$DATA_DIR"/*_context.h5ad; do
    donor=$(basename "$f" _context.h5ad)
    DONORS+=("$donor")
done

if [ ${#DONORS[@]} -eq 0 ]; then
    echo "ERROR: No *_context.h5ad files found in $DATA_DIR"
    echo "Run prepare_openproblems_benchmark.py first."
    exit 1
fi

echo "Found ${#DONORS[@]} donors: ${DONORS[*]}"
echo "Checkpoint: $CKPT"
echo "Gene list: $GENES"
echo ""

for donor in "${DONORS[@]}"; do
    echo "============================================================"
    echo "Running STACK for donor: $donor"
    echo "============================================================"

    ctx="$DATA_DIR/${donor}_context.h5ad"
    test="$DATA_DIR/${donor}_test.h5ad"
    outdir="$OUTPUT_ROOT/stack_${donor}"

    mkdir -p "$outdir"

    "$STACK_BIN" \
        --checkpoint "$CKPT" \
        --base-adata "$ctx" \
        --test-adata "$test" \
        --genelist "$GENES" \
        --output-dir "$outdir" \
        --split-column sm_name \
        --device cuda \
        --show-progress

    echo "Done: $donor → $outdir"
    echo ""
done

echo "All donors complete."
echo "Output: $OUTPUT_ROOT/"
ls -la "$OUTPUT_ROOT/stack_"*
