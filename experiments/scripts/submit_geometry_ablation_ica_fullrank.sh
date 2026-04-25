#!/bin/bash
# Submit the follow-up ica_fullrank row of the Interp-Q2 output-geometry
# ablation. Mirrors submit_geometry_ablation_parallel.sh but fixes
# y_decomposition=ica_fullrank: one Hydra multirun per (model × dataset) over
# 5 folds = 5 jobs per config × 6 configs = 30 SLURM array jobs total.
#
# Motivation: the existing `ica` row is FastICA *within* the top-128 PCA
# subspace (sklearn whitens via PCA to k=128 before rotating). This variant
# fits FastICA at the maximum available rank and keeps the 128 sources with
# largest |excess kurtosis|, stepping outside the top-128 PCA subspace.
#
# Usage: bash experiments/scripts/submit_geometry_ablation_ica_fullrank.sh

set -uo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
REPO_DIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
cd "$REPO_DIR"

LOGDIR=/tmp/claude/geometry_icafr_submit_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOGDIR"
echo "logs in: $LOGDIR"

CONFIGS=(
  tabpfn_multiview_nadig_hepg2_perturbseq
  tabpfn_multiview_nadig_jurkat_perturbseq
  tabpfn_multiview_replogle_rpe1_essential_unfiltered_perturbseq
  tabicl_multiview_nadig_hepg2_perturbseq
  tabicl_multiview_nadig_jurkat_perturbseq
  tabicl_multiview_replogle_rpe1_essential_unfiltered_perturbseq
)

launch_geom() {
  local CFG=$1
  local LOGFILE="$LOGDIR/${CFG}.log"
  echo "[ica_fr] launching $CFG -> $LOGFILE"
  timeout --signal=SIGKILL 600 $PYTHON experiments/scripts/train.py \
    --config-name "$CFG" \
    --multirun \
    launcher=slurm \
    logger.project=tfm_decomp_ablation \
    data.split_id=0,1,2,3,4 \
    model.y_decomposition=ica_fullrank \
    model.geometry_seed=42 \
    > "$LOGFILE" 2>&1
}

for CFG in "${CONFIGS[@]}"; do
  launch_geom "$CFG" &
  sleep 2
done

echo ""
echo "6 invocations backgrounded. Waiting (max 10 min for timeouts)..."
wait
echo ""
echo "=== Done. Each invocation's log in $LOGDIR ==="
ls -la "$LOGDIR"
echo ""
echo "Expected: 6 SLURM arrays x 5 jobs = 30 total."
echo "Monitor via:"
echo "    squeue -u \$USER"
echo "    https://czi.wandb.io/gpalla/tfm_decomp_ablation"
