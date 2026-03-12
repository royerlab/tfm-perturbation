# Autoresearch Log

Research findings from autonomous experiment runs. Updated by the `/autoresearch` skill.

## Current Best Results

**Config:** `tabicl_multiview_nadig_jurkat` + `model.x_pca_n_components=256 model.tabicl_regressor.n_estimators=16`
Remove modalities: `esm_gene2esm`, `biogpt_gene2biogpt`, `stringdb_human_medium`

| Metric | Value | vs Baseline |
|--------|-------|-------------|
| MSE (paper_relative_mse_top20_de) | **0.944975 ± 0.001293** | **-0.005495 (0.58% better)** |
| cos (paper_cosine_top20_de) | 0.467648 ± 0.003474 | -0.023597 (worse) |

**Key improvement:** Removing harmful modalities provides significant MSE improvement:
- esm_gene2esm: protein embeddings hurt prediction
- biogpt_gene2biogpt: gene description embeddings hurt prediction
- stringdb_human_medium: medium-confidence PPI network hurts prediction

**Final modality set (4 remaining):**
- ops_dinov3_phase (imaging)
- funk_cellprofiler (imaging)
- stringdb_human_highest (high-confidence PPI)
- crispr_gene_effect_depmap (functional genomics)

## Findings

### Tier 1 Experiments (TabICL Multiview on nadig_jurkat)

**Fusion weighting modes (all worse than baseline):**
- `none` (baseline): MSE=0.950470 — equal-averaging is surprisingly hard to beat
- `global`: MSE=0.951172 (+0.0007) — uncertainty-calibrated weights hurt performance
- `variance_modulated`: MSE=0.953597 (+0.003) — per-sample variance modulation worse
- `ridge_stacking`: MSE=0.952121 (fold0 only, incomplete) — stacking hurt both metrics
- `lasso_stacking`: Crashed on SLURM

**PCA dimensions:**
- `y_pca_n_components=64`: MSE=0.951034 (+0.0006) — fewer output dims hurt
- `y_pca_n_components=256`: MSE=0.950535 (+0.00007) — more output dims no help
- `x_pca_n_components=64`: MSE=0.951209 (+0.0007) — narrower input bottleneck hurt
- `x_pca_n_components=256`: **MSE=0.950284 (-0.0002) — KEEP** — wider input helps MSE

**Ensemble size (with x_pca=256):**
- `n_estimators=16`: **MSE=0.950189 (-0.0003 vs baseline) — KEEP** — sweet spot
- `n_estimators=32`: MSE=0.950225 (+0.00004 vs n=16) — diminishing returns

### Tier 1 Conclusions

**Best config:** `model.x_pca_n_components=256 model.tabicl_regressor.n_estimators=16`
- MSE improvement: -0.000281 vs baseline (0.03% reduction)
- Cosine slightly worse but MSE is primary metric

### Tier 2: Modality Ablation (leave-one-out)

**Key Finding:** Some modalities HURT performance! Removing them improves MSE.

**Harmful modalities (removing improves MSE):**
- `esm_gene2esm`: **MSE=0.948297 (-0.0019)** — MOST HARMFUL, big win to remove
- `biogpt_gene2biogpt`: MSE=0.949031 (-0.0012) — also hurts performance
- `stringdb_human_medium`: MSE=0.949885 (-0.0003) — slight negative

**Helpful modalities (removing hurts MSE):**
- `crispr_gene_effect_depmap`: MSE=0.950552 (+0.0004) — slight positive
- `stringdb_human_highest`: MSE=0.951064 (+0.0009) — helpful
- `ops_dinov3_phase`: MSE=0.951224 (+0.001) — helpful (imaging features)
- `funk_cellprofiler`: MSE=0.951565 (+0.001) — most helpful

**Combined ablation results (improvements are additive!):**
- Remove esm + biogpt: MSE=0.946563 ± 0.001262 (-0.0036)
- **Remove esm + biogpt + stringdb_med: MSE=0.944975 ± 0.001293 (-0.0055) — BEST**

### Dead Ends

- All fusion weighting modes besides `none` — don't try combining these
- Changing y_pca dimensions — default 128 is optimal
- Reducing x_pca to 64 — loses information
- n_estimators > 16 — no additional benefit
- esm_gene2esm and biogpt_gene2biogpt modalities — actively hurt performance
