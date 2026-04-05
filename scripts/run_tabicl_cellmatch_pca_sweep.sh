#!/usr/bin/env bash
# PCA sweep: vary n_pca for TabICLCellMatch on all donors via SLURM.
# Expects prepare_openproblems_benchmark.py to have been run first.
#
# Output: $OUTPUT_ROOT/tabicl_pca${N}_${donor}/ per combo
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
DATA_DIR=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full
OUTPUT_ROOT=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems
TRAIN_SCRIPT=experiments/scripts/train.py
VENV_ACTIVATE=/hpc/mydata/giovanni.palla/venv/py312/bin/activate

SOURCE_CT="T cells"
TARGET_CTS='[NK cells,B cells,Myeloid cells]'
PCA_VALUES=(10 20 50 100 200)

# Auto-detect donor h5ad files (exclude _context/_test files)
DONOR_FILES=()
for f in "$DATA_DIR"/*.h5ad; do
    base=$(basename "$f")
    if [[ "$base" == *_context.h5ad ]] || [[ "$base" == *_test.h5ad ]] || [[ "$base" == sc_counts* ]]; then
        continue
    fi
    DONOR_FILES+=("$f")
done

if [ ${#DONOR_FILES[@]} -eq 0 ]; then
    echo "ERROR: No donor h5ad files found in $DATA_DIR"
    echo "Run prepare_openproblems_benchmark.py first."
    exit 1
fi

echo "Donor files (${#DONOR_FILES[@]}):"
printf '  %s\n' "${DONOR_FILES[@]}"
echo "Source: $SOURCE_CT | Targets: $TARGET_CTS"
echo "PCA sweep: ${PCA_VALUES[*]}"
echo ""

cd "$(dirname "$0")/.."

for n_pca in "${PCA_VALUES[@]}"; do
    for f in "${DONOR_FILES[@]}"; do
        donor=$(basename "$f" .h5ad)
        outdir="$OUTPUT_ROOT/tabicl_pca${n_pca}_${donor}"

        sbatch --job-name="tabicl_pca${n_pca}_${donor}" \
               --partition=gpu \
               --gpus-per-node=1 \
               --cpus-per-task=8 \
               --mem=128G \
               --time=24:00:00 \
               --output="$outdir/slurm_%j.out" \
               --error="$outdir/slurm_%j.err" \
               --wrap="
source $VENV_ACTIVATE
cd $(pwd)
$PYTHON $TRAIN_SCRIPT \
    --config-name config \
    model=transcriptomics/tabicl_cellmatch_base \
    output_dir=$outdir \
    'model.data_file_path=$f' \
    'model.source_cell_type=$SOURCE_CT' \
    'model.target_cell_types=$TARGET_CTS' \
    model.matching_method=ot \
    model.n_pca=$n_pca
"

        echo "  Submitted: tabicl_pca${n_pca}_${donor} → $outdir"
    done
done

echo ""
echo "All jobs submitted. Monitor with: squeue -u \$USER"
