#!/usr/bin/env bash
# Run CatBoostCellMatch sweep on HVG data (5k genes) via SLURM.
# Variants: gene-level (y_pca=false), pca50, pca200
# NOTE: pca100 already ran via run_catboost_cellmatch_hvg_benchmark.sh
set -euo pipefail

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
    if [[ "$base" == *_hvg_context.h5ad ]] || [[ "$base" == *_hvg_test.h5ad ]]; then
        continue
    fi
    DONOR_FILES+=("$f")
done

if [ ${#DONOR_FILES[@]} -eq 0 ]; then
    echo "ERROR: No *_hvg.h5ad donor files found in $DATA_DIR"
    exit 1
fi

cd "$(dirname "$0")/.."

# --- Gene-level (y_pca=false): CatBoost MultiRMSE on 5k targets ---
for f in "${DONOR_FILES[@]}"; do
    donor=$(basename "$f" _hvg.h5ad)
    outdir="$OUTPUT_ROOT/catboost_hvg_gene_${donor}"

    sbatch --job-name="catboost_hvg_gene_${donor}" \
           --partition=gpu \
           --gpus-per-node=1 \
           --cpus-per-task=8 \
           --mem=128G \
           --time=48:00:00 \
           --output="$outdir/slurm_%j.out" \
           --error="$outdir/slurm_%j.err" \
           --wrap="
source $VENV_ACTIVATE
cd $(pwd)
$PYTHON $TRAIN_SCRIPT \
    --config-name config \
    model=transcriptomics/catboost_cellmatch_base \
    output_dir=$outdir \
    'model.data_file_path=$f' \
    'model.source_cell_type=$SOURCE_CT' \
    'model.target_cell_types=$TARGET_CTS' \
    model.matching_method=ot \
    model.n_pca=100 \
    model.y_pca=false
"
    echo "  Submitted: catboost_hvg_gene $donor → $outdir"
done

# --- pca50 ---
for f in "${DONOR_FILES[@]}"; do
    donor=$(basename "$f" _hvg.h5ad)
    outdir="$OUTPUT_ROOT/catboost_hvg_pca50_${donor}"

    sbatch --job-name="catboost_hvg_pca50_${donor}" \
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
    model=transcriptomics/catboost_cellmatch_base \
    output_dir=$outdir \
    'model.data_file_path=$f' \
    'model.source_cell_type=$SOURCE_CT' \
    'model.target_cell_types=$TARGET_CTS' \
    model.matching_method=ot \
    model.n_pca=50
"
    echo "  Submitted: catboost_hvg_pca50 $donor → $outdir"
done

# --- pca200 ---
for f in "${DONOR_FILES[@]}"; do
    donor=$(basename "$f" _hvg.h5ad)
    outdir="$OUTPUT_ROOT/catboost_hvg_pca200_${donor}"

    sbatch --job-name="catboost_hvg_pca200_${donor}" \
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
    model=transcriptomics/catboost_cellmatch_base \
    output_dir=$outdir \
    'model.data_file_path=$f' \
    'model.source_cell_type=$SOURCE_CT' \
    'model.target_cell_types=$TARGET_CTS' \
    model.matching_method=ot \
    model.n_pca=200
"
    echo "  Submitted: catboost_hvg_pca200 $donor → $outdir"
done

echo ""
echo "All CatBoost HVG sweep jobs submitted."
echo "  gene-level: 3 jobs (48h each)"
echo "  pca50: 3 jobs"
echo "  pca200: 3 jobs"
echo "  pca100: already completed"
