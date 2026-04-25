#!/bin/bash
# Submit Interp-Q3 TFM representation probing campaign in parallel.
#
# Plan: experiments/research_log_interp_q3_probing.md
#
# For each of the 6 (model × dataset) configs, submit one Hydra multirun over
# 5 folds. Total = 30 SLURM jobs.
#
# Uses the same `timeout 600 SIGKILL` pattern as
# `submit_geometry_ablation_parallel.sh` to avoid blocking on submitit
# polling — sbatch submission persists after the wrapping Python exits.
#
# The probe pipeline is lighter than the Q1/Q2 full TFM runs:
# - TabPFN jobs: ~15 min (K=20 y-PCs × 5-fold CV for leak-free train embeddings)
# - TabICL jobs: ~5-10 min (K=20 y-PC regressors for prediction rep)
#
# v3 changes vs v1: extract train embeddings via K-fold CV so each train row is
# embedded from a fit where it was NOT in the TabPFN context (avoids trivial
# leakage when x_query ⊂ x_context, which compounded across K-fit averaging).
#
# Usage: bash experiments/scripts/submit_probing_ablation_parallel.sh

set -uo pipefail  # no -e: timeout exits 124, don't halt the pipeline

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
REPO_DIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
cd "$REPO_DIR"

LOGDIR=/tmp/claude/probing_submit_$(date +%Y%m%d_%H%M%S)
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

launch_probe() {
  local CFG=$1
  local LOGFILE="$LOGDIR/${CFG}.log"
  echo "[probe] launching $CFG -> $LOGFILE"
  timeout --signal=SIGKILL 600 $PYTHON experiments/scripts/probe_tfm_representations.py \
    --config-name "$CFG" \
    --multirun \
    launcher=slurm \
    hydra.launcher.exclude=gpu-h-2 \
    logger.project=tfm_probe_ablation_v3 \
    data.split_id=0,1,2,3,4 \
    > "$LOGFILE" 2>&1
}

for CFG in "${CONFIGS[@]}"; do
  launch_probe "$CFG" &
  sleep 2
done

echo ""
echo "6 invocations backgrounded. Waiting (max 10 min for timeouts)..."
wait
echo ""
echo "=== Done. Each invocation's log in $LOGDIR ==="
ls -la "$LOGDIR"
echo ""
echo "Expected: 6 SLURM arrays × 5 jobs = 30 total."
echo "Monitor via:"
echo "    squeue -u \$USER"
echo "    https://czi.wandb.io/gpalla/tfm_probe_ablation_v3"
