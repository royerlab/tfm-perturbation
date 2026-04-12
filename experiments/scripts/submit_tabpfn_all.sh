#!/bin/bash
# Submit all TabPFN multiview jobs: 10 configs x 5 folds = 50 SLURM jobs
set -euo pipefail

export SCIPY_ARRAY_API=1

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
SCRIPT=experiments/scripts/train.py

CONFIGS=(
    # Non-perturbseq
    tabpfn_multiview_nadig_jurkat
    tabpfn_multiview_nadig_hepg2
    tabpfn_multiview_replogle_k562_gw
    tabpfn_multiview_replogle_k562_essential_unfiltered
    tabpfn_multiview_replogle_rpe1_essential_unfiltered
    # Perturbseq
    tabpfn_multiview_nadig_jurkat_perturbseq
    tabpfn_multiview_nadig_hepg2_perturbseq
    tabpfn_multiview_replogle_k562_gw_perturbseq
    tabpfn_multiview_replogle_k562_essential_unfiltered_perturbseq
    tabpfn_multiview_replogle_rpe1_essential_unfiltered_perturbseq
)

for CONFIG in "${CONFIGS[@]}"; do
    echo "Submitting: $CONFIG"
    $PYTHON $SCRIPT --config-name "$CONFIG" --multirun launcher=slurm data.split_id=0,1,2,3,4 &
    sleep 5  # stagger submissions
done

echo "All configs submitted, waiting for SLURM dispatches..."
wait
echo "Done."
