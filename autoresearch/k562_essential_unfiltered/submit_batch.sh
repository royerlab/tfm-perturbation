#!/bin/bash
# IMPORTANT: Must run with bash (not zsh) — zsh expands ~ in Hydra overrides
# K562 Essential Unfiltered: Dedicated PCA-based autoresearch
# Usage: bash autoresearch/k562_essential_unfiltered/submit_batch.sh
# Working dir: bold-owl-acek worktree

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
WORKDIR=/hpc/mydata/giovanni.palla/repos/ops_multi_modal/.claude/worktrees/bold-owl-acek
cd "$WORKDIR"

CONFIG="tabicl_multiview_replogle_k562_essential_unfiltered"
SLURM_OPTS="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=120 hydra.launcher.cpus_per_task=8 hydra.launcher.mem_gb=64 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"
COMMON="logger.enabled=false data.split_id=0"
PROJECT="tabicl_k562_autoresearch"

# ============================================================================
# BATCH 1: PCA Baseline + Preprocessing Sweep (16 jobs)
# ============================================================================
echo "=== BATCH 1: Submitting PCA Baseline + Preprocessing Sweep ==="

# 1. Baseline (7 mods, defaults)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  2>&1 | tail -5 &

# 2. n_estimators=16
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.tabicl_regressor.n_estimators=16 \
  2>&1 | tail -5 &

# 3. n_estimators=32
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.tabicl_regressor.n_estimators=32 \
  2>&1 | tail -5 &

# 4. feat_shuffle=none
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.tabicl_regressor.feat_shuffle_method=none \
  2>&1 | tail -5 &

# 5. feat_shuffle=random
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.tabicl_regressor.feat_shuffle_method=random \
  2>&1 | tail -5 &

# 6. norm=robust
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.tabicl_regressor.norm_methods=robust \
  2>&1 | tail -5 &

# 7. norm=none
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.tabicl_regressor.norm_methods=none \
  2>&1 | tail -5 &

# 8. norm=power
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.tabicl_regressor.norm_methods=power \
  2>&1 | tail -5 &

wait
echo "=== Batch 1a (norm/shuffle/estimators) submitted ==="

# 9. outlier=2.0
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.tabicl_regressor.outlier_threshold=2.0 \
  2>&1 | tail -5 &

# 10. outlier=3.5
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.tabicl_regressor.outlier_threshold=3.5 \
  2>&1 | tail -5 &

# 11. outlier=8.0
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.tabicl_regressor.outlier_threshold=8.0 \
  2>&1 | tail -5 &

# 12. scale_rep=false
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.scale_representation=false \
  2>&1 | tail -5 &

# 13. scale_genes=false
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.scale_genes=false \
  2>&1 | tail -5 &

# 14. scale_rep=false + scale_genes=false
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.scale_representation=false model.scale_genes=false \
  2>&1 | tail -5 &

# 15. y_pca=64
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.y_pca_n_components=64 \
  2>&1 | tail -5 &

# 16. x_pca=256
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_b1 \
  model.x_pca_n_components=256 \
  2>&1 | tail -5 &

wait
echo "=== Batch 1b (outlier/scale/pca) submitted ==="

# ============================================================================
# BATCH 2: Modality Ablation LOO (7 jobs)
# Each gets a unique project name to avoid config hash collisions
# (Hydra's ~ delete doesn't change the config hash)
# ============================================================================
echo "=== BATCH 2: Submitting Modality Ablation LOO ==="

# 17. Remove ops_dinov3_phase
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_loo_no_ops_dinov3_phase \
  ~model.modality_pickle_paths.ops_dinov3_phase \
  2>&1 | tail -5 &

# 18. Remove funk_cellprofiler
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_loo_no_funk_cellprofiler \
  ~model.modality_pickle_paths.funk_cellprofiler \
  2>&1 | tail -5 &

# 19. Remove biogpt_gene2biogpt
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_loo_no_biogpt_gene2biogpt \
  ~model.modality_pickle_paths.biogpt_gene2biogpt \
  2>&1 | tail -5 &

# 20. Remove esm_gene2esm
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_loo_no_esm_gene2esm \
  ~model.modality_pickle_paths.esm_gene2esm \
  2>&1 | tail -5 &

# 21. Remove stringdb_human_medium
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_loo_no_stringdb_human_medium \
  ~model.modality_pickle_paths.stringdb_human_medium \
  2>&1 | tail -5 &

# 22. Remove stringdb_human_highest
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_loo_no_stringdb_human_highest \
  ~model.modality_pickle_paths.stringdb_human_highest \
  2>&1 | tail -5 &

# 23. Remove crispr_gene_effect_depmap
$PYTHON experiments/scripts/train.py --multirun \
  --config-name $CONFIG \
  $SLURM_OPTS $COMMON \
  logger.project=${PROJECT}_loo_no_crispr_gene_effect_depmap \
  ~model.modality_pickle_paths.crispr_gene_effect_depmap \
  2>&1 | tail -5 &

wait
echo "=== Batch 2 (LOO ablation) submitted ==="

echo "=== ALL BATCH 1-2 JOBS SUBMITTED (23 total) ==="
