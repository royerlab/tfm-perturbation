#!/usr/bin/env bash
# Run STACK predictions for all donors via SLURM (one job per donor, parallel).
# Expects prepare_openproblems_benchmark.py to have been run first.
#
# Output: $OUTPUT_ROOT/stack_${donor}/ per donor
set -euo pipefail

CKPT=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/tutorial-pred-model/bc_large_aligned.ckpt
GENES=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/tutorial-pred-model/basecount_1000per_15000max.pkl
DATA_DIR=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full
OUTPUT_ROOT=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems
STACK_BIN=/hpc/mydata/giovanni.palla/venv/py312/bin/stack-generation
VENV_ACTIVATE=/hpc/mydata/giovanni.palla/venv/py312/bin/activate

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

echo "Submitting ${#DONORS[@]} SLURM jobs: ${DONORS[*]}"

for donor in "${DONORS[@]}"; do
    ctx="$DATA_DIR/${donor}_context.h5ad"
    test="$DATA_DIR/${donor}_test.h5ad"
    outdir="$OUTPUT_ROOT/stack_${donor}"

    mkdir -p "$outdir"

    sbatch --job-name="stack_${donor}" \
           --partition=gpu \
           --gpus-per-node=1 \
           --cpus-per-task=8 \
           --mem=128G \
           --time=6:00:00 \
           --output="$outdir/slurm_%j.out" \
           --error="$outdir/slurm_%j.err" \
           --wrap="
source $VENV_ACTIVATE
$STACK_BIN \
    --checkpoint $CKPT \
    --base-adata $ctx \
    --test-adata $test \
    --genelist $GENES \
    --output-dir $outdir \
    --split-column sm_name \
    --device cuda \
    --show-progress
"

    echo "  Submitted: $donor → $outdir"
done

echo ""
echo "All jobs submitted. Monitor with: squeue -u \$USER"
