#!/usr/bin/env bash
# Run STACK predictions on 2k-HVG data via SLURM.
set -euo pipefail

CKPT=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/tutorial-pred-model/bc_large_aligned.ckpt
GENES=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/tutorial-pred-model/basecount_1000per_15000max.pkl
DATA_DIR=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full
OUTPUT_ROOT=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems_hvg2k
STACK_BIN=/hpc/mydata/giovanni.palla/venv/py312/bin/stack-generation
VENV_ACTIVATE=/hpc/mydata/giovanni.palla/venv/py312/bin/activate

DONORS=()
for f in "$DATA_DIR"/*_hvg2k_context.h5ad; do
    donor=$(basename "$f" _hvg2k_context.h5ad)
    DONORS+=("$donor")
done

if [ ${#DONORS[@]} -eq 0 ]; then
    echo "ERROR: No *_hvg2k_context.h5ad files found in $DATA_DIR"
    echo "Run prepare_openproblems_hvg2k.py first."
    exit 1
fi

echo "Submitting ${#DONORS[@]} SLURM jobs (2k HVG): ${DONORS[*]}"

for donor in "${DONORS[@]}"; do
    ctx="$DATA_DIR/${donor}_hvg2k_context.h5ad"
    test="$DATA_DIR/${donor}_hvg2k_test.h5ad"
    outdir="$OUTPUT_ROOT/stack_hvg2k_${donor}"

    mkdir -p "$outdir"

    sbatch --job-name="stack_hvg2k_${donor}" \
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
echo "All 2k-HVG STACK jobs submitted. Monitor with: squeue -u \$USER"
