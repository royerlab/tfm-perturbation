#!/usr/bin/env bash
# Run TabPFNCellMatch (n_pca=100) on HVG-filtered data (5k genes) via SLURM.
set -euo pipefail

export SCIPY_ARRAY_API=1

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
DATA_DIR=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full
OUTPUT_ROOT=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems_hvg
TRAIN_SCRIPT=experiments/scripts/train.py
VENV_ACTIVATE=/hpc/mydata/giovanni.palla/venv/py312/bin/activate

SOURCE_CT="T cells"
TARGET_CTS='[NK cells,B cells,Myeloid cells]'

# Auto-detect HVG donor files
DONOR_FILES=()
for f in "$DATA_DIR"/*_hvg.h5ad; do
    base=$(basename "$f")
    # Skip context/test files
    if [[ "$base" == *_hvg_context.h5ad ]] || [[ "$base" == *_hvg_test.h5ad ]]; then
        continue
    fi
    DONOR_FILES+=("$f")
done

if [ ${#DONOR_FILES[@]} -eq 0 ]; then
    echo "ERROR: No *_hvg.h5ad donor files found in $DATA_DIR"
    exit 1
fi

echo "Donor files (${#DONOR_FILES[@]}):"
printf '  %s\n' "${DONOR_FILES[@]}"
echo "Source: $SOURCE_CT | Targets: $TARGET_CTS"
echo ""

cd "$(dirname "$0")/.."

for f in "${DONOR_FILES[@]}"; do
    donor=$(basename "$f" _hvg.h5ad)
    outdir="$OUTPUT_ROOT/tabpfn_hvg_pca100_${donor}"

    mkdir -p "$outdir"

    sbatch --job-name="tabpfn_hvg_${donor}" \
           --partition=gpu \
           --gpus-per-node=1 \
           --cpus-per-task=8 \
           --mem=128G \
           --time=24:00:00 \
           --output="$outdir/slurm_%j.out" \
           --error="$outdir/slurm_%j.err" \
           --wrap="
export SCIPY_ARRAY_API=1
source $VENV_ACTIVATE
cd $(pwd)
$PYTHON $TRAIN_SCRIPT \
    --config-name config \
    model=transcriptomics/tabpfn_cellmatch_base \
    output_dir=$outdir \
    'model.data_file_path=$f' \
    'model.source_cell_type=$SOURCE_CT' \
    'model.target_cell_types=$TARGET_CTS' \
    model.matching_method=ot \
    model.n_pca=100
"

    echo "  Submitted: $donor → $outdir"
done

echo ""
echo "All HVG TabPFN jobs submitted. Monitor with: squeue -u \$USER"
