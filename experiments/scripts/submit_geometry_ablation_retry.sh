#!/bin/bash
# Retry the 48 Q2 jobs that failed on the bad SLURM node gpu-h-2.
#
# Background: the initial submission (arrays 31108095–31108100) landed 48 tasks
# on gpu-h-2, all of which exited with a spurious
#   `hydra.errors.MissingConfigException: Cannot find primary config '...'`
# Tasks that ran on other nodes (gpu-h-5, gpu-g-2, etc.) succeeded normally;
# the interactive probe re-loaded the config cleanly. → gpu-h-2 has a stale
# NFS / env view.
#
# Failed combos: for each TabPFN config (hepg2, jurkat, rpe1), tasks 9–24:
#   task 9       → split_id=1, y=nmf                         (1 job)
#   tasks 10–24  → split_id∈{2,3,4} × y∈{5 decomps}         (15 jobs)
# → 16 jobs per TabPFN config × 3 configs = 48 total.
#
# Two multiruns per config (the two sub-grids above) to avoid re-running the
# 9 already-successful tasks. `hydra.launcher.exclude=gpu-h-2` keeps SLURM
# from re-scheduling us back onto the bad node.

set -uo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
REPO_DIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
cd "$REPO_DIR"

LOGDIR=/tmp/claude/geometry_retry_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOGDIR"
echo "logs in: $LOGDIR"

CONFIGS=(
  tabpfn_multiview_nadig_hepg2_perturbseq
  tabpfn_multiview_nadig_jurkat_perturbseq
  tabpfn_multiview_replogle_rpe1_essential_unfiltered_perturbseq
)

launch_split1_nmf() {
  local CFG=$1
  local LOGFILE="$LOGDIR/${CFG}__split1_nmf.log"
  echo "[retry] $CFG split=1 nmf -> $LOGFILE"
  timeout --signal=SIGKILL 600 $PYTHON experiments/scripts/train.py \
    --config-name "$CFG" \
    --multirun \
    launcher=slurm \
    logger.project=tfm_decomp_ablation \
    data.split_id=1 \
    model.y_decomposition=nmf \
    model.geometry_seed=42 \
    hydra.launcher.exclude=gpu-h-2 \
    > "$LOGFILE" 2>&1
}

launch_splits234_all() {
  local CFG=$1
  local LOGFILE="$LOGDIR/${CFG}__splits234_all.log"
  echo "[retry] $CFG splits=2,3,4 × all 5 decomps -> $LOGFILE"
  timeout --signal=SIGKILL 600 $PYTHON experiments/scripts/train.py \
    --config-name "$CFG" \
    --multirun \
    launcher=slurm \
    logger.project=tfm_decomp_ablation \
    data.split_id=2,3,4 \
    model.y_decomposition=pca_tail,gaussian_projection,pca_random_rot,ica,nmf \
    model.geometry_seed=42 \
    hydra.launcher.exclude=gpu-h-2 \
    > "$LOGFILE" 2>&1
}

for CFG in "${CONFIGS[@]}"; do
  launch_split1_nmf "$CFG" &
  sleep 2
  launch_splits234_all "$CFG" &
  sleep 2
done

echo ""
echo "6 invocations backgrounded. Waiting (max 10 min for timeouts)..."
wait

echo ""
echo "=== Done. Log files in $LOGDIR ==="
ls -la "$LOGDIR"
echo ""
echo "Expected: 3 configs × (1 + 15) = 48 new jobs."
echo "Monitor: squeue -u \$USER | grep -E '^[[:space:]]*3110[89]|^[[:space:]]*3111'"
