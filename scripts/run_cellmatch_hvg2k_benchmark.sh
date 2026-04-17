#!/usr/bin/env bash
# Run TabICL + CatBoost (n_pca=100, OT) on 2k-HVG data via SLURM.
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
DATA_DIR=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full
OUTPUT_ROOT=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems_hvg2k
TRAIN_SCRIPT=experiments/scripts/train.py
VENV_ACTIVATE=/hpc/mydata/giovanni.palla/venv/py312/bin/activate

SOURCE_CT="T cells"
TARGET_CTS='[NK cells,B cells,Myeloid cells]'

MODELS=("tabicl" "catboost")
MODEL_CONFIGS=("transcriptomics/tabicl_cellmatch_base" "transcriptomics/catboost_cellmatch_base")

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

echo "Models: ${MODELS[*]}"
echo "Donor files (${#DONOR_FILES[@]}):"
printf '  %s\n' "${DONOR_FILES[@]}"
echo ""

cd "$(dirname "$0")/.."

for i in "${!MODELS[@]}"; do
    model="${MODELS[$i]}"
    config="${MODEL_CONFIGS[$i]}"

    for f in "${DONOR_FILES[@]}"; do
        donor=$(basename "$f" _hvg2k.h5ad)
        outdir="$OUTPUT_ROOT/${model}_hvg2k_pca100_${donor}"

        mkdir -p "$outdir"

        sbatch --job-name="${model}_hvg2k_${donor}" \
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
    model=$config \
    output_dir=$outdir \
    'model.data_file_path=$f' \
    'model.source_cell_type=$SOURCE_CT' \
    'model.target_cell_types=$TARGET_CTS' \
    model.matching_method=ot \
    model.n_pca=100
"

        echo "  Submitted: $model $donor → $outdir"
    done
done

echo ""
echo "All 2k-HVG jobs submitted. Monitor with: squeue -u \$USER"
