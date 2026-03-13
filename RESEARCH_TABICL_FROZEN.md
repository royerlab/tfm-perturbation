# Autoresearch Log

Research findings from autonomous experiment runs. Updated by the `/autoresearch` skill.

## Current Best Results

**Config:** `tabicl_multiview_nadig_jurkat` +
```
model.x_pca_n_components=256
model.tabicl_regressor.n_estimators=16
model.tabicl_regressor.feat_shuffle_method=none
model.tabicl_regressor.outlier_threshold=8.0
model.tabicl_regressor.norm_methods=robust
model.scale_representation=false
```
Remove modalities: `esm_gene2esm`, `biogpt_gene2biogpt`, `stringdb_human_medium`

| Metric | Value | vs Baseline |
|--------|-------|-------------|
| MSE (paper_relative_mse_top20_de) | **0.942666 ± 0.002414** | **-0.007804 (0.82% better)** |
| cos (paper_cosine_top20_de) | TBD | TBD |

**Key improvements (cumulative):**
1. Remove harmful modalities (esm, biogpt, stringdb_med): -0.58%
2. Disable feature shuffling (feat_shuffle_method=none): -0.16% additional
3. Increase outlier threshold (outlier_threshold=8.0): -0.03% additional
4. Disable representation scaling (scale_representation=false): marginal
5. Use robust normalization (norm_methods=robust): -0.05% additional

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
- outlier_threshold=2.0 — too aggressive clipping hurts
- scale_genes=false when combined with other changes — over-optimization
- Combining 4+ hyperparameter changes — diminishing/negative returns
- norm_methods=quantile — worse than default
- outlier_threshold=16 — no better than 8
- feat_shuffle_method=shift — no better than none

### Tier 3: Hyperparameter Experiments (TabICL internals & preprocessing)

All experiments build on Tier 2 best config:
`x_pca=256, n_estimators=16, remove esm+biogpt+stringdb_med`

**All 8 experiments improved over Tier 2 baseline (0.944975)!**

| Experiment | MSE | vs Tier 2 Baseline |
|------------|-----|-------------------|
| **feat_shuffle_method=none** | **0.9435 ± 0.0020** | **-0.16% (BEST)** |
| outlier_threshold=8.0 | 0.9438 ± 0.0021 | -0.12% |
| scale_representation=false | 0.9439 ± 0.0019 | -0.12% |
| scale_genes=false | 0.9439 ± 0.0023 | -0.11% |
| norm_methods=[none,power,quantile,robust] | 0.9439 ± 0.0022 | -0.11% |
| norm_methods=none | 0.9441 ± 0.0021 | -0.10% |
| feat_shuffle_method=random | 0.9442 ± 0.0021 | -0.08% |
| outlier_threshold=2.0 | 0.9447 ± 0.0020 | -0.02% |

**Key findings:**
- Disabling feature shuffling (`feat_shuffle_method=none`) gives best individual improvement
- More permissive outlier threshold (8.0) beats aggressive (2.0) — let signal through
- Scaling changes (scale_representation/scale_genes=false) both help slightly
- All norm_methods variants help, but marginal differences

### Tier 3 Conclusions

**New best config:** `feat_shuffle_method=none` added to Tier 2 best
- MSE: 0.943467 ± 0.002037 (-0.74% vs original baseline)

### Tier 4: Combination Experiments

Combined top Tier 3 improvements to test if effects are additive:

| Experiment | MSE | vs Tier 3 Best | vs Original |
|------------|-----|----------------|-------------|
| **shuffle=none + outlier=8 + scale_rep=false** | **0.9431 ± 0.0022** | **-0.03% (BEST)** | **-0.77%** |
| shuffle=none + outlier=8 | 0.9432 ± 0.0020 | -0.03% | -0.77% |
| shuffle=none + scale_rep=false | 0.9433 ± 0.0022 | -0.02% | -0.75% |
| shuffle=none + outlier=8 + scale_rep=false + scale_genes=false | 0.9435 ± 0.0025 | +0.01% (WORSE) | -0.73% |

**Key findings:**
- Combining top 3 improvements (shuffle=none, outlier=8, scale_rep=false) gives best result
- Adding scale_genes=false hurts — over-optimization
- Effects are only marginally additive; most gain comes from shuffle=none alone

### Tier 4 Conclusions

**Tier 4 best config achieved 0.77% improvement over original baseline**

### Tier 5: Normalization Deep Dive

Tested individual normalization methods with Tier 4 best config:

| Experiment | MSE | vs Tier 4 Best |
|------------|-----|----------------|
| **norm_methods=robust** | **0.9427 ± 0.0024** | **-0.05% (NEW BEST)** |
| norm_methods=power | 0.9432 ± 0.0022 | +0.00% |
| outlier_threshold=16 | 0.9432 ± 0.0022 | +0.00% |
| feat_shuffle_method=shift | 0.9434 ± 0.0021 | +0.03% |
| norm_methods=quantile | 0.9445 ± 0.0018 | +0.14% (worse) |

**Key finding:** Robust normalization (median/IQR scaling) provides additional improvement!
- More outlier-resistant than default power transform
- Works well with outlier_threshold=8.0 (complementary)

### Final Optimization Path

1. Baseline: MSE=0.9505
2. + x_pca=256, n_estimators=16: MSE=0.9502 (-0.03%)
3. + Remove harmful modalities: MSE=0.9450 (-0.58%)
4. + feat_shuffle=none: MSE=0.9435 (-0.74%)
5. + outlier=8 + scale_rep=false: MSE=0.9431 (-0.77%)
6. + norm_methods=robust: **MSE=0.9427 (-0.82%)**
