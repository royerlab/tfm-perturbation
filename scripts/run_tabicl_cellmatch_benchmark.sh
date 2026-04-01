#!/usr/bin/env bash
# Run TabICLCellMatch on all donors via Hydra multirun + SLURM.
# Expects prepare_openproblems_benchmark.py to have been run first.
#
# After running prepare_openproblems_benchmark.py, update SOURCE_CT and TARGET_CTS
# below with the values it prints.
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
DATA_DIR=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full
TRAIN_SCRIPT=experiments/scripts/train.py

# --- Cell type labels (update after running prepare_openproblems_benchmark.py) ---
SOURCE_CT="T cells"
TARGET_CTS='[NK cells,B cells,Myeloid cells]'

# Auto-detect donor h5ad files (exclude _context/_test files)
DONOR_FILES=()
for f in "$DATA_DIR"/*.h5ad; do
    base=$(basename "$f")
    # Skip context, test, and raw sc_counts files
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

# Join paths with comma for Hydra multirun
IFS=','
DATA_PATHS="${DONOR_FILES[*]}"
unset IFS

echo "Donor files (${#DONOR_FILES[@]}):"
printf '  %s\n' "${DONOR_FILES[@]}"
echo ""
echo "Source cell type: $SOURCE_CT"
echo "Target cell types: $TARGET_CTS"
echo ""

cd "$(dirname "$0")/.."

$PYTHON "$TRAIN_SCRIPT" \
    --multirun \
    --config-name config \
    launcher=slurm \
    model=transcriptomics/tabicl_cellmatch_base \
    "model.data_file_path=$DATA_PATHS" \
    "model.source_cell_type=$SOURCE_CT" \
    "model.target_cell_types=$TARGET_CTS" \
    model.matching_method=ot
