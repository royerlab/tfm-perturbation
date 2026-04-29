#!/bin/bash
# Modality leave-one-out ablation — perturbseq variant.
#
# Replaces the old single-cell-line single-model Figure 9 (Jurkat / TabICL,
# 1 fold) with a fuller version: drop one of the 6 top embedding modalities
# (esm, biogpt, funk, strmed, strhigh, crispr) from the multi-modal feature
# set and measure the resulting performance hit.
#
# Scope: 2 models (TabICL, TabPFN) × 2 datasets (Jurkat, RPE1 Essential) × 7
# conditions (1 baseline + 6 LOO drops) × 5 folds = 140 SLURM jobs.
#
# We use dedicated `loo_no_X_plus_perturbseq_{ds}.yaml` modality configs
# (auto-generated next to top_plus_perturbseq_{ds}.yaml) instead of the
# `~model.modality_pickle_paths.X` deletion syntax — the latter is excluded
# from `_build_sweep_folder_name`'s hash, so all LOO variants for a fold
# would collide on the same output dir and overwrite each other.
#
# Uses the same `timeout 600 SIGKILL` trick as the geometry ablation script
# so submitit's blocking wait doesn't pin Python for hours.
#
# Usage: bash experiments/scripts/submit_modality_loo_parallel.sh
set -uo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
REPO_DIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal
cd "$REPO_DIR"

LOGDIR=/tmp/claude/modality_loo_submit_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOGDIR"
echo "logs in: $LOGDIR"

# (config_name, dataset_short_name) pairs
declare -A DS_SHORT=(
  [tabicl_multiview_nadig_jurkat_perturbseq]=jurkat
  [tabicl_multiview_replogle_rpe1_essential_unfiltered_perturbseq]=rpe1_essential
  [tabpfn_multiview_nadig_jurkat_perturbseq]=jurkat
  [tabpfn_multiview_replogle_rpe1_essential_unfiltered_perturbseq]=rpe1_essential
)
CONFIGS=(
  tabicl_multiview_nadig_jurkat_perturbseq
  tabicl_multiview_replogle_rpe1_essential_unfiltered_perturbseq
  tabpfn_multiview_nadig_jurkat_perturbseq
  tabpfn_multiview_replogle_rpe1_essential_unfiltered_perturbseq
)

LOO_SHORT=(esm biogpt funk strmed strhigh crispr)

launch() {
  local CFG=$1
  local LABEL=$2  # "baseline" or "loo_no_<short>"
  local LOG="$LOGDIR/${CFG}__${LABEL}.log"
  shift 2
  echo "[$LABEL] launching $CFG -> $LOG"
  timeout --signal=SIGKILL 600 $PYTHON experiments/scripts/train.py \
    --config-name "$CFG" \
    --multirun \
    launcher=slurm \
    hydra.launcher.timeout_min=2880 \
    logger.project=modality_loo_perturbseq \
    data.split_id=0,1,2,3,4 \
    "$@" \
    > "$LOG" 2>&1
}

for CFG in "${CONFIGS[@]}"; do
  ds=${DS_SHORT[$CFG]}
  launch "$CFG" "baseline" &
  sleep 2
  for SHORT in "${LOO_SHORT[@]}"; do
    launch "$CFG" "loo_no_${SHORT}" "modality=loo_no_${SHORT}_plus_perturbseq_${ds}" &
    sleep 2
  done
done

echo ""
echo "28 invocations backgrounded. Waiting (max 10 min for timeouts)..."
wait
echo ""
echo "=== Done. Each invocation's log in $LOGDIR ==="
ls -la "$LOGDIR" | head
echo ""
echo "Expected: 28 SLURM arrays × 5 folds = 140 total jobs."
echo "Monitor via:"
echo "    squeue -u \$USER"
echo "    https://czi.wandb.io/gpalla/modality_loo_perturbseq"
