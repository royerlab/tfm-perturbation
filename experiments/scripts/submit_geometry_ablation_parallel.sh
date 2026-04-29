#!/bin/bash
# Submit Interp-Q2 output-geometry ablation in parallel.
#
# Plan: experiments/research_log_interp_q2_geometry.md
#
# For each of the 6 (model × dataset) configs, submit one Hydra multirun over
# 5 new y_decomposition modes × 5 folds = 25 SLURM array jobs. Total = 150.
#
# Uses the same `timeout 600 SIGKILL` trick as
# `submit_supportset_ablation_parallel.sh`: Python blocks on submitit until the
# array completes by default, so we kill the caller once sbatch has returned —
# the SLURM arrays persist beyond it.
#
# Usage: bash experiments/scripts/submit_geometry_ablation_parallel.sh

set -uo pipefail  # no -e: timeout exits 124, don't halt the pipeline

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
REPO_DIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
cd "$REPO_DIR"

LOGDIR=/tmp/claude/geometry_submit_$(date +%Y%m%d_%H%M%S)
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
  echo "[geom] launching $CFG -> $LOGFILE"
  timeout --signal=SIGKILL 600 $PYTHON experiments/scripts/train.py \
    --config-name "$CFG" \
    --multirun \
    launcher=slurm \
    hydra.launcher.timeout_min=2880 \
    logger.project=tfm_decomp_ablation \
    data.split_id=0,1,2,3,4 \
    model.y_decomposition=pca_tail,gaussian_projection,pca_random_rot,ica,nmf \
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
echo "Expected: 6 SLURM arrays × 25 jobs = 150 total."
echo "Monitor via:"
echo "    squeue -u \$USER"
echo "    https://czi.wandb.io/gpalla/tfm_decomp_ablation"
