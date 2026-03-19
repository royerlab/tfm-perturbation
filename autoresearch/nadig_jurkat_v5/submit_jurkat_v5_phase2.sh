#!/bin/bash
# nadig_jurkat v5 Phase 2: Exploit the modality selection breakthrough
# Phase 1 found: 3 mods (str_h+str_m+dinov3) → 0.6712 (-12.0%)
# Phase 2: combine best modality subset with parameter tuning
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
cd /hpc/mydata/giovanni.palla/repos/ops_multi_modal

SLURM="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=120 hydra.launcher.cpus_per_task=8 hydra.launcher.mem_gb=64 hydra.launcher.partition=gpu hydra.launcher.gpus_per_node=1"
COMMON="logger.enabled=false data.split_id=0"
CFG="tabicl_multiview_nadig_jurkat"

# v4 Best PCA settings
PCA_BEST="model.scale_representation=true model.scale_genes=false model.tabicl_regressor.feat_shuffle_method=none model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5 model.tabicl_regressor.norm_methods=robust"

# ============================================================================
# BATCH J: Best-3b + y_pca sweep (7 jobs)
# The breakthrough subset (str_h+str_m+dinov3) at 0.6712 was tested at
# default y_pca=128. Lower y_pca helped all other configs. Huge opportunity.
# ============================================================================
echo "=== BATCH J: Best-3b + y_pca sweep ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_best3b_ypca_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.fusion_weighting_mode=global \
  model.y_pca_n_components=16,24,32,48,64,80,96 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH K: Best-3b + x_pca sweep (5 jobs)
# Lower x_pca might also help with fewer modalities.
# ============================================================================
echo "=== BATCH K: Best-3b + x_pca sweep ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_best3b_xpca_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.fusion_weighting_mode=global \
  model.x_pca_n_components=32,48,64,96,192 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH L: Best-3b + n_estimators (4 jobs)
# More ensemble members with the winning subset.
# ============================================================================
echo "=== BATCH L: Best-3b + n_estimators ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_best3b_nest_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.fusion_weighting_mode=global \
  model.tabicl_regressor.n_estimators=24,32,48,64 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH M: Best-3b + lasso/ridge stacking + alpha (10 jobs)
# Now with stacking_alpha exposed in config. Test stacking fusion
# modes on the winning subset.
# ============================================================================
echo "=== BATCH M: Best-3b + stacking ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_best3b_lasso_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.fusion_weighting_mode=lasso_stacking \
  model.stacking_alpha=0.01,0.1,0.5,1.0,5.0 \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_best3b_ridge_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.fusion_weighting_mode=ridge_stacking \
  model.stacking_alpha=0.01,0.1,0.5,5.0,10.0 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH N: Best-3b + combined best params (6 jobs)
# Stack y_pca + n_est + outlier with the winning subset.
# ============================================================================
echo "=== BATCH N: Best-3b kitchen sink ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_best3b_kitchen_jurkat \
  modality=subset_best3b \
  model.scale_representation=true model.scale_genes=false \
  model.fusion_weighting_mode=global \
  model.tabicl_regressor.norm_methods=robust \
  model.tabicl_regressor.feat_shuffle_method=none \
  model.tabicl_regressor.outlier_threshold=3.0 \
  model.y_pca_n_components=32,48 \
  model.tabicl_regressor.n_estimators=24,32,48 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH O: Best-3b + concat mode (3 jobs)
# concat hurts with 7 mods but might help with only 3 targeted mods.
# ============================================================================
echo "=== BATCH O: Best-3b + concat ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_best3b_concat_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.concat_modality_features=true \
  model.x_pca_n_components=32,64,128 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH P: Pathway-only + param tuning (6 jobs)
# Pathway-only (str_h+str_m+crispr) was #2 at 0.6816. Tune it too.
# ============================================================================
echo "=== BATCH P: Pathway-only + tuning ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_pathway_ypca_jurkat \
  $PCA_BEST \
  modality=subset_pathway \
  model.fusion_weighting_mode=global \
  model.y_pca_n_components=32,48,64,80,96,112 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH Q: More 3-mod & 4-mod subsets (10 jobs)
# Explore modality combinations around the winning ones.
# ============================================================================
echo "=== BATCH Q: Additional modality subsets ==="

# 3-mod: str_h + str_m + funk_cp (replace dinov3 with funk)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_3mod_strfunk_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  'model.modality_pickle_paths={stringdb_human_highest:/hpc/projects/icd.fast.ops/multpert/presage/cache/pathway_embeddings/stringdb.human.highest.pkl,stringdb_human_medium:/hpc/projects/icd.fast.ops/multpert/presage/cache/pathway_embeddings/stringdb.human.medium.pkl,funk_cellprofiler:/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/funk.cellprofiler.embeddings.pkl}' \
  2>&1 | tail -3 &
sleep 3

wait
echo "=== All Phase 2 batches submitting ==="

# ============================================================================
# BATCH R: Re-run failed Batch B with 7 mods (now with stacking_alpha fix)
# ============================================================================
echo "=== BATCH R: Re-run failed alpha sweeps (7 mods) ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_lasso_7mod_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=lasso_stacking \
  model.stacking_alpha=0.01,0.1,0.5,1.0,5.0 \
  2>&1 | tail -3 &
sleep 3

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_ridge_7mod_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=ridge_stacking \
  model.stacking_alpha=0.01,0.1,0.5,5.0,10.0 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH S: Best-3b + scale_genes + fusion combos (4 jobs)
# ============================================================================
echo "=== BATCH S: Best-3b + scale_genes ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_best3b_sg_jurkat \
  modality=subset_best3b \
  model.scale_representation=true model.scale_genes=true \
  model.tabicl_regressor.feat_shuffle_method=none \
  model.tabicl_regressor.n_estimators=16 \
  model.tabicl_regressor.outlier_threshold=3.5 \
  model.tabicl_regressor.norm_methods=robust \
  model.fusion_weighting_mode=global \
  model.y_pca_n_components=32,48,64,128 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH T: Best-3b + variance_modulated fusion (1 job)
# Never tested on any dataset.
# ============================================================================
echo "=== BATCH T: Best-3b + variance_modulated ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_best3b_varmod_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.fusion_weighting_mode=variance_modulated \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH U: Best-3b multi-seed robustness (4 jobs)
# Confirm the 0.6712 is not a fluke.
# ============================================================================
echo "=== BATCH U: Best-3b multi-seed ==="

$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM \
  logger.enabled=false \
  logger.project=tabicl_v5p2_best3b_seeds_jurkat \
  $PCA_BEST \
  modality=subset_best3b \
  model.fusion_weighting_mode=global \
  data.split_id=0 \
  seed=0,1,2,3 \
  2>&1 | tail -3 &
sleep 3

# ============================================================================
# BATCH V: 4-mod subsets (add 1 to winning 3) (4 jobs)
# ============================================================================
echo "=== BATCH V: 4-modality subsets ==="

# best3b + crispr
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_4mod_crispr_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  'model.modality_pickle_paths={stringdb_human_highest:/hpc/projects/icd.fast.ops/multpert/presage/cache/pathway_embeddings/stringdb.human.highest.pkl,stringdb_human_medium:/hpc/projects/icd.fast.ops/multpert/presage/cache/pathway_embeddings/stringdb.human.medium.pkl,ops_dinov3_phase:/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/cellxstate_pseudobulk_dinov3_phase.pkl,crispr_gene_effect_depmap:/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/CRISPRGeneEffectDepMap.pkl}' \
  2>&1 | tail -3 &
sleep 3

# best3b + funk_cellprofiler
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_4mod_funk_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  'model.modality_pickle_paths={stringdb_human_highest:/hpc/projects/icd.fast.ops/multpert/presage/cache/pathway_embeddings/stringdb.human.highest.pkl,stringdb_human_medium:/hpc/projects/icd.fast.ops/multpert/presage/cache/pathway_embeddings/stringdb.human.medium.pkl,ops_dinov3_phase:/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/cellxstate_pseudobulk_dinov3_phase.pkl,funk_cellprofiler:/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/funk.cellprofiler.embeddings.pkl}' \
  2>&1 | tail -3 &
sleep 3

# best3b + stringdb_human_high (add the third stringdb network)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_4mod_strhigh2_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  'model.modality_pickle_paths={stringdb_human_highest:/hpc/projects/icd.fast.ops/multpert/presage/cache/pathway_embeddings/stringdb.human.highest.pkl,stringdb_human_medium:/hpc/projects/icd.fast.ops/multpert/presage/cache/pathway_embeddings/stringdb.human.medium.pkl,stringdb_human_high:/hpc/projects/icd.fast.ops/multpert/presage/cache/pathway_embeddings/stringdb.human.high.pkl,ops_dinov3_phase:/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/cellxstate_pseudobulk_dinov3_phase.pkl}' \
  2>&1 | tail -3 &
sleep 3

# best3b + genept_ada (GenePT helped at 9 mods level)
$PYTHON experiments/scripts/train.py --multirun \
  --config-name "$CFG" \
  $SLURM $COMMON \
  logger.project=tabicl_v5p2_4mod_genept_jurkat \
  $PCA_BEST \
  model.fusion_weighting_mode=global \
  'model.modality_pickle_paths={stringdb_human_highest:/hpc/projects/icd.fast.ops/multpert/presage/cache/pathway_embeddings/stringdb.human.highest.pkl,stringdb_human_medium:/hpc/projects/icd.fast.ops/multpert/presage/cache/pathway_embeddings/stringdb.human.medium.pkl,ops_dinov3_phase:/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/cellxstate_pseudobulk_dinov3_phase.pkl,genept_ada:/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/GenePT_ada.pkl}' \
  2>&1 | tail -3 &
sleep 3

wait
echo ""
echo "======================================"
echo "  JURKAT v5 PHASE 2 ALL SUBMITTED"
echo "  ~74 SLURM jobs"
echo "======================================"
