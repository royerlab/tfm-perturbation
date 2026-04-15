#!/usr/bin/env bash
# Run TabICL (n_pca=100, NN matching) on 2k-HVG data via SLURM.
set -euo pipefail

export SCIPY_ARRAY_API=1

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
DATA_DIR=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full
OUTPUT_ROOT=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems_hvg2k
TRAIN_SCRIPT=experiments/scripts/train.py
VENV_ACTIVATE=/hpc/mydata/giovanni.palla/venv/py312/bin/activate

SOURCE_CT="T cells"
TARGET_CTS='[NK cells,B cells,Myeloid cells]'

# Auto-detect donor files
DONOR_FILES=()
for f in "$DATA_DIR"/*_hvg2k.h5ad; do
    base=$(basename "$f")
    if [[ "$base" == *_hvg2k_context.h5ad ]] || [[ "$base" == *_hvg2k_test.h5ad ]]; then
        continue
    fi
    DONOR_FILES+=("$f")
done

if [ ${#DONOR_FILES[@]} -eq 0 ]; then
    echo "ERROR: No *_hvg2k.h5ad donor files found in $DATA_DIR"
    echo "Run prepare_openproblems_hvg2k.py first."
    exit 1
fi

echo "TabICL NN — Donor files (${#DONOR_FILES[@]}):"
printf '  %s\n' "${DONOR_FILES[@]}"
echo ""

cd "$(dirname "$0")/../.."

for f in "${DONOR_FILES[@]}"; do
    donor=$(basename "$f" _hvg2k.h5ad)
    outdir="$OUTPUT_ROOT/tabicl_hvg2k_pca100_nn_${donor}"

    mkdir -p "$outdir"

    sbatch --job-name="tabicl_nn_hvg2k_${donor}" \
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
    model=transcriptomics/tabicl_cellmatch_base \
    output_dir=$outdir \
    'model.data_file_path=$f' \
    'model.source_cell_type=$SOURCE_CT' \
    'model.target_cell_types=$TARGET_CTS' \
    model.matching_method=nn \
    model.n_pca=100 \
    model.tabicl_regressor.n_estimators=16 \
    model.tabicl_regressor.norm_methods=robust \
    model.tabicl_regressor.feat_shuffle_method=none \
    model.tabicl_regressor.outlier_threshold=3.5
"

    echo "  Submitted: tabicl_nn $donor → $outdir"
done

echo ""
echo "All TabICL NN HVG2k jobs submitted."
