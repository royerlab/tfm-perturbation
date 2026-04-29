#!/usr/bin/env bash
# Context cell count sweep: TabICL + CatBoost on subsampled HVG data via SLURM.
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
DATA_DIR=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full
OUTPUT_ROOT=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems_hvg
TRAIN_SCRIPT=experiments/scripts/train.py
VENV_ACTIVATE=/hpc/mydata/giovanni.palla/venv/py312/bin/activate

SOURCE_CT="T cells"
TARGET_CTS='[NK cells,B cells,Myeloid cells]'

MODELS=("tabicl" "catboost")
MODEL_CONFIGS=("transcriptomics/tabicl_cellmatch_base" "transcriptomics/catboost_cellmatch_base")
FRACTIONS=(0.1 0.25 0.5 0.75)

# Auto-detect donors from subsampled files
DONORS=()
for f in "$DATA_DIR"/*_hvg_sub0.1.h5ad; do
    donor=$(basename "$f" _hvg_sub0.1.h5ad)
    DONORS+=("$donor")
done

if [ ${#DONORS[@]} -eq 0 ]; then
    echo "ERROR: No *_hvg_sub0.1.h5ad files found in $DATA_DIR"
    echo "Run prepare_openproblems_hvg_subsample.py first."
    exit 1
fi

echo "Models: ${MODELS[*]}"
echo "Donors (${#DONORS[@]}): ${DONORS[*]}"
echo "Fractions: ${FRACTIONS[*]}"
echo "Total jobs: $(( ${#MODELS[@]} * ${#DONORS[@]} * ${#FRACTIONS[@]} ))"
echo ""

cd "$(dirname "$0")/.."

for i in "${!MODELS[@]}"; do
    model="${MODELS[$i]}"
    config="${MODEL_CONFIGS[$i]}"

    for donor in "${DONORS[@]}"; do
        for frac in "${FRACTIONS[@]}"; do
            f="$DATA_DIR/${donor}_hvg_sub${frac}.h5ad"
            outdir="$OUTPUT_ROOT/${model}_hvg_pca100_sub${frac}_${donor}"

            mkdir -p "$outdir"

            sbatch --job-name="${model}_sub${frac}_${donor}" \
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

            echo "  Submitted: $model sub$frac $donor → $outdir"
        done
    done
done

echo ""
echo "All context sweep jobs submitted. Monitor with: squeue -u \$USER"
