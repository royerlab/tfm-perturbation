#!/bin/bash
# Parallel resubmit for Interp-Q1 support-set ablation.
#
# Why this exists: the plain `submit_supportset_ablation.sh` serializes on
# Hydra+submitit's default behavior (Python polls the submitted SLURM array
# to completion before returning). With 12 invocations × ~2h each, that
# would take >24h to get all 180 jobs onto the queue.
#
# This script launches each multirun in parallel, wraps each Python call in
# `timeout 600 SIGKILL`, and lets the SLURM array continue running after
# Python is killed (submitit's sbatch submission persists beyond the caller).
#
# SKIPS `tabpfn_multiview_nadig_hepg2_perturbseq × random` — already
# submitted as SLURM array 31028368 by the serial attempt.
#
# Usage: bash experiments/scripts/submit_supportset_ablation_parallel.sh

set -uo pipefail  # no -e: timeout exits 124, don't halt the pipeline

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
REPO_DIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
cd "$REPO_DIR"

LOGDIR=/tmp/claude/supportset_submit_$(date +%Y%m%d_%H%M%S)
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

launch_random() {
  local CFG=$1
  local LOGFILE="$LOGDIR/random_${CFG}.log"
  echo "[random] launching $CFG -> $LOGFILE"
  timeout --signal=SIGKILL 600 $PYTHON experiments/scripts/train.py \
    --config-name "$CFG" \
    --multirun \
    launcher=slurm \
    logger.project=tfm_supportset_random \
    data.split_id=0,1,2,3,4 \
    model.pct_train=0.25,0.5,0.75 \
    model.pct_train_seed=42 \
    model.train_selection=random \
    > "$LOGFILE" 2>&1
}

launch_fps() {
  local CFG=$1
  local LOGFILE="$LOGDIR/fps_${CFG}.log"
  echo "[fps]    launching $CFG -> $LOGFILE"
  timeout --signal=SIGKILL 600 $PYTHON experiments/scripts/train.py \
    --config-name "$CFG" \
    --multirun \
    launcher=slurm \
    logger.project=tfm_supportset_fps \
    data.split_id=0,1,2,3,4 \
    model.pct_train=0.25,0.5,0.75 \
    model.train_selection=fps_effect \
    > "$LOGFILE" 2>&1
}

# --- Random arm: SKIP config #0 (tabpfn hepg2 already submitted as array 31028368) ---
for CFG in "${CONFIGS[@]:1}"; do
  launch_random "$CFG" &
  sleep 2
done

# --- FPS arm: all 6 configs ---
for CFG in "${CONFIGS[@]}"; do
  launch_fps "$CFG" &
  sleep 2
done

echo ""
echo "11 invocations backgrounded. Waiting (max 10 min for timeouts)..."
wait
echo ""
echo "=== Done. Each invocation's log in $LOGDIR ==="
ls -la "$LOGDIR"
echo ""
echo "Expected: 5 random + 6 fps = 11 new SLURM arrays × 15 jobs = 165 new jobs"
echo "Plus already-submitted array 31028368 (15 jobs) = 180 total"
