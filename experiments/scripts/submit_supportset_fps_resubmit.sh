#!/bin/bash
# FPS-only resubmission for Interp-Q1 support-set ablation.
#
# Why this exists: the original FPS arm (2026-04-16) silently ran with
# pre-FPS model code — the `_fps_select` branch was uncommitted at
# submission time, so both arms produced identical random-subset results.
# The FPS code landed in commit 8b06004 (2026-04-17); this script
# resubmits the FPS arm against that corrected codebase.
#
# Each multirun launches 3 pcts × 5 folds = 15 SLURM array jobs.
# 6 configs × 15 = 90 total.
#
# Runs in parallel with a 10-minute timeout per Python invocation
# (mirrors submit_supportset_ablation_parallel.sh workaround).

set -uo pipefail  # no -e: timeout exits 124, don't halt

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
REPO_DIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
cd "$REPO_DIR"

LOGDIR=/tmp/claude/supportset_fps_resubmit_$(date +%Y%m%d_%H%M%S)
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

launch_fps() {
  local CFG=$1
  local LOGFILE="$LOGDIR/fps_${CFG}.log"
  echo "[fps] launching $CFG -> $LOGFILE"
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

for CFG in "${CONFIGS[@]}"; do
  launch_fps "$CFG" &
  sleep 2
done

echo ""
echo "6 FPS invocations backgrounded. Waiting (max 10 min for timeouts)..."
wait
echo ""
echo "=== Done. Logs in $LOGDIR ==="
ls -la "$LOGDIR"
echo ""
echo "Expected: 6 new SLURM arrays × 15 jobs = 90 FPS jobs"
echo "Monitor via: squeue -u \$USER"
