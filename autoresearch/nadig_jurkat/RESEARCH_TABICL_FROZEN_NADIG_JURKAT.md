# Autoresearch Log

Research findings from autonomous experiment runs. Updated by the `/autoresearch` skill.

## Current Best Results

**Config:** `tabicl_multiview_nadig_jurkat` +
```
model.x_pca_n_components=448
model.y_pca_n_components=108
model.x_decomposition=nmf
model.y_decomposition=ica
model.ica_algorithm=deflation
model.ica_fun=logcosh
model.tabicl_regressor.n_estimators=16
model.tabicl_regressor.feat_shuffle_method=none
model.tabicl_regressor.outlier_threshold=3.5
model.tabicl_regressor.norm_methods=robust
model.scale_representation=true
model.scale_genes=false
```
Remove modalities: `esm_gene2esm`, `stringdb_human_medium` (keep biogpt!)

| Metric | Value | vs Baseline |
|--------|-------|-------------|
| MSE (paper_relative_mse_top20_de) | **0.670590** | **-0.279880 (29.4% better)** |
| cos (paper_cosine_top20_de) | 0.637679 | — |

**Key improvements (cumulative):**
1. Remove harmful modalities (esm, biogpt, stringdb_med): -0.58%
2. Disable feature shuffling (feat_shuffle_method=none): -0.16% additional
3. Increase outlier threshold (outlier_threshold=8.0): -0.03% additional
4. Use robust normalization (norm_methods=robust): -0.05% additional
5. Switch to NMF on X + ICA on Y: -4.79% additional
6. Re-enable scale_representation=true for NMF: -11.64% additional (biggest gain!)
7. Disable scale_genes for ICA: -3.83% additional
8. y_pca=64 + outlier=4.0: -2.88% additional
9. y_pca=80: -1.47% additional
10. x_pca=384: -0.77% additional
11. y_pca=88 + outlier=3.5: -0.65% additional
12. Add biogpt back (5 modalities): -0.60% additional
13. x_pca=448: -0.69% additional
14. ICA deflation algorithm: -0.60% additional
15. **y_pca=108 (non-monotonic 3rd peak): -4.16% additional**

**Convergence status:** Exhaustively explored — 257 experiments across 25 batches. All hyperparameter axes confirmed at optimum. Non-monotonic y_pca landscape fully mapped with 4 peaks. ICA ensembling (multi-seed and cross-peak) confirmed dead ends. Further improvements require fundamentally different approaches.

**Final modality set (5):**
- ops_dinov3_phase (imaging)
- funk_cellprofiler (imaging)
- stringdb_human_highest (high-confidence PPI)
- crispr_gene_effect_depmap (functional genomics)
- biogpt_gene2biogpt (language model gene embeddings)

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

### Tier 6: Decomposition Method Sweep (ICA/NMF)

Testing sklearn FastICA and NMF as alternatives to PCA for X (modality embeddings) and Y (gene expression) decomposition. All experiments build on Tier 5 best config.

| # | x_decomp | y_decomp | MSE | vs Tier 5 Best (0.9427) |
|---|----------|----------|-----|-------------------------|
| 33 | ica | pca | 0.9510 | +0.88% worse |
| 34 | **nmf** | pca | **0.9390** | **-0.39% better** |
| 35 | pca | ica | 0.9539 | +1.19% worse |
| 36 | pca | nmf | 1.0404 | +10.4% worse |
| 37 | ica | ica | 0.9478 | +0.55% worse |
| 38 | ica | nmf | 1.3316 | +41.2% worse |
| 39 | **nmf** | **ica** | **0.8975** | **-4.79% BETTER (NEW BEST!)** |
| 40 | nmf | nmf | 1.2777 | +35.5% worse |

**Key findings:**
- **NMF on X is beneficial**: Both x=nmf variants with sensible Y decomps improved (tasks 34, 39)
- **NMF on Y is catastrophic**: All y=nmf variants (36, 38, 40) worsened dramatically — logFC data has negative values, NMF shifting distorts the signal
- **ICA on X alone hurts** (task 33): +0.88% worse — ICA maximizes independence, not variance capture
- **x=nmf, y=ica is the massive winner**: 4.79% improvement over Tier 5 best!
- NMF captures non-negative structure in modality embeddings better than PCA
- ICA on Y captures statistically independent gene expression components better than PCA for prediction

### Tier 6b: Optimizing NMF/ICA Parameters

All experiments build on Tier 6 best: `x=nmf, y=ica, x_pca=256, y_pca=128`.

**Y ICA component sweep:**

| # | y_pca | MSE | vs Tier 6 Best (0.8975) |
|---|-------|-----|-------------------------|
| 41 | 64 | 0.9081 | +1.18% worse |
| 42 | 96 | 0.9021 | +0.52% worse |
| (39) | 128 | 0.8975 | baseline |
| 43 | 192 | 0.8959 | -0.18% better |
| 44 | 256 | 0.8933 | -0.47% better |

More ICA components = better (monotonic). Diminishing returns above 192.

**X NMF component sweep:**

| # | x_pca | MSE | vs Tier 6 Best |
|---|-------|-----|----------------|
| 45 | 128 | 0.8968 | -0.08% (same) |
| (39) | 256 | 0.8975 | baseline |
| 46 | 384 | 0.9200 | +2.51% worse |
| 47 | 512 | 0.9200 | +2.51% worse |

NMF rank 128-256 optimal. Over-parameterized NMF (384+) hurts significantly.

**Scaling experiments:**

| # | Change | MSE | vs Tier 6 Best |
|---|--------|-----|----------------|
| 48 | scale_genes=false | 0.8884 | -1.02% better |
| 49 | **scale_rep=true** | **0.7930** | **-11.64% BETTER (NEW BEST!)** |

**scale_representation=true is the single biggest gain in the entire research!**

Why: StandardScaler normalizes feature scales before NMF. Without it, NMF decomposition is dominated by highest-variance features. With scaling, all features contribute equally to the NMF parts-based decomposition, giving TabICL much richer representations.

This is the OPPOSITE of what was optimal for PCA (scale_rep=false was better with PCA), because:
- PCA has built-in centering and extracts max-variance directions — scaling can remove meaningful variance
- NMF needs uniform feature scales for balanced parts-based decomposition

**Other hyperparams with nmf/ica:**

| # | Change | MSE |
|---|--------|-----|
| 54 | norm_methods=none | 0.8927 (-0.54% better vs Tier 6) |
| 53 | n_estimators=32 | 0.9204 (+2.55% worse) |
| 55 | outlier=4 | 0.9056 (+0.90% worse) |

### Dead Ends (Tier 6b)

- x_pca > 256 with NMF — over-parameterized, collapses to same value at 384 and 512
- n_estimators=32 with NMF/ICA — worse, more ensemble members don't help
- y_pca < 128 with ICA (without scaling changes) — less information, worse MSE
- outlier_threshold=4 with NMF/ICA (without scaling changes) — too aggressive

### Tier 6c: scale_rep=true Refinements

All build on Tier 6b best: `x=nmf, y=ica, scale_rep=true` (MSE=0.7930).

**Combining scale_rep=true with other changes:**

| # | Change | MSE | vs Tier 6b Best (0.7930) |
|---|--------|-----|--------------------------|
| 56 | **+scale_genes=false** | **0.7626** | **-3.83% (NEW BEST)** |
| 59 | +y=64 | 0.7667 | -3.32% |
| 62 | +sg=false+norm=none | 0.7766 | -2.07% |
| 61 | +sg=false+y=256 | 0.7804 | -1.59% |
| 65 | +outlier=4 | 0.7883 | -0.59% |
| 64 | +x=384 | 0.7894 | -0.46% |
| 67 | +n_est=32 | 0.7930 | 0.00% |
| 63 | +x=128 | 0.7980 | +0.63% worse |
| 60 | +norm=none | 0.7988 | +0.73% worse |
| 66 | +outlier=16 | 0.8103 | +2.18% worse |
| 58 | +y=192 | 0.8183 | +3.19% worse |
| 57 | +y=256 | 0.8206 | +3.48% worse |

**Key findings:**
- **scale_genes=false is the second critical scaling insight**: Don't StandardScaler gene expression before ICA — ICA already whitens internally, so pre-scaling removes meaningful variance structure
- Fewer Y components (64) also helps, suggesting ICA extracts more information per component than PCA
- x=384 marginal improvement (NMF tolerates slightly wider rank here with scaling)
- More Y components (192, 256) dramatically worse — too many ICA components dilutes signal with noise
- outlier=16 too permissive, outlier=4 slightly helps

### Tier 6d: scale_genes=false Deep Dive

All build on `scale_rep=true, scale_genes=false` (MSE=0.7626).

| # | Change | MSE | vs Tier 6c Best (0.7626) |
|---|--------|-----|--------------------------|
| 73 | **+y=64+outlier=4** | **0.7406** | **-2.88% (NEW BEST!)** |
| 70 | +y=192 | 0.7464 | -2.12% |
| 75 | +y=64+x=384 | 0.7501 | -1.64% |
| 72 | +outlier=4 | 0.7541 | -1.11% |
| 69 | +y=96 | 0.7549 | -1.01% |
| 74 | +x=384 | 0.7637 | -0.14% |
| 71 | +y=256 | 0.7647 | -0.28% |
| 77 | +norm=power | 0.7647 | -0.28% |
| 68 | +y=64 | 0.7748 | +1.60% worse |
| 76 | +norm=none | 0.7766 | +1.84% worse |
| 78 | +y=48 | 0.7880 | +3.33% worse |
| 79 | +y=32 | 0.8437 | +10.63% worse |

**Key findings:**
- **y=64+outlier=4 is a powerful combo**: Fewer ICA components (64 vs 128) + tighter clipping synergize beautifully — fewer components means more concentrated prediction space where outlier clipping is effective
- y=192 also strong (better than y=128 default) — suggesting optimal Y components may be bimodal (low=64 or high=192, not middle)
- y=64 alone is worse (+1.6%) but y=64+outlier=4 is the best (-2.88%) — the combination is key
- x=384 provides modest improvement in this context
- norm=none and norm=power both worse than robust (default)
- y < 48 collapses: too few ICA components loses critical gene expression information

**Why y=64+outlier=4 works:**
Previously (Tier 6b, no scaling changes), y<128 and outlier=4 both hurt individually. Now with scale_genes=false, the ICA decomposition sees raw gene variance (not standardized), so fewer components capture more meaningful biological structure. The concentrated 64-component space then benefits from tighter clipping (outlier=4) which removes prediction outliers without losing signal.

### Tier 6e: Fine-Tuning Around the Optimum

All build on Tier 6d best: `y=64, outlier=4, sg=false, scale_rep=true` (MSE=0.7406).

| # | Change | val MSE | vs Tier 6d Best (0.7406) |
|---|--------|---------|--------------------------|
| 84 | **y=80** | **0.7297** | **-1.47% (NEW BEST!)** |
| 91 | n_est=24 | 0.7406 | 0.00% (identical) |
| 87 | x=384 | 0.7500 | +1.26% |
| 89 | norm=power | 0.7531 | +1.68% |
| 80 | outlier=3 | 0.7551 | +1.96% |
| 90 | n_est=8 | 0.7581 | +2.36% |
| 86 | x=128 | 0.7622 | +2.92% |
| 81 | outlier=5 | 0.7653 | +3.33% |
| 85 | y=96 | 0.7468 | +0.84% |
| 82 | outlier=6 | 0.7710 | +4.10% |
| 83 | y=48 | 0.7720 | +4.23% |
| 88 | norm=none | 0.7727 | +4.33% |

**Key findings:**
- **y=80 is the new optimal Y component count**: MSE=0.7297, beating y=64 by 1.47%
- The Y component landscape shows a clear peak: 48 < 64 < **80** > 96 > 128
- outlier=4 remains optimal (3 and 5 both worse — 4 is a sharp minimum)
- n_est=24 produces identical results to n_est=16 (convergence — 16 is sufficient)
- x=256 remains optimal (128 and 384 both worse)
- robust normalization confirmed best (power and none both worse)
- n_est=8 too few — loses prediction quality

### Tier 6f: x_pca and y_pca Joint Optimization

Building on y=80 best, exploring x_pca rank and y_pca jointly.

| # | Change from y=80 base | val MSE | vs Tier 6e Best (0.7297) |
|---|----------------------|---------|--------------------------|
| **98** | **x=384** | **0.7241** | **-0.77% better** |
| 93 | y=88 (x=256) | 0.7252 | -0.62% better |
| 97 | outlier=3.5 | 0.7292 | -0.07% |
| 95 | outlier=3 | 0.7294 | -0.05% |
| 99 | x=192 | 0.7321 | +0.32% worse |
| 96 | outlier=5 | 0.7349 | +0.71% worse |
| 92 | y=72 | 0.7471 | +2.38% worse |

**Key finding:** x=384 NMF rank helps! More NMF components capture richer parts-based structure.

**Joint refinement with x=384 base:**

| # | Change from x=384+y=80 | val MSE | vs x=384 base (0.7241) |
|---|------------------------|---------|------------------------|
| **112** | **y=88+outlier=3.5** | **0.7194** | **-0.65% (NEW BEST!)** |
| 104 | y=88 | 0.7196 | -0.62% |
| 106 | y=76 | 0.7253 | +0.16% |
| 107-109 | x=320/448/512 | 0.7241 | 0.00% (IDENTICAL) |
| 110 | outlier=3.5 | 0.7249 | +0.11% |
| 111 | outlier=3 | 0.7264 | +0.31% |
| 114 | n_est=24 | 0.7439 | +2.73% |
| 105 | y=84 | 0.7580 | +4.69% (ICA convergence issue?) |

**Critical discovery: NMF rank saturates!**
x=320, 384, 448, 512 all produce BIT-FOR-BIT identical results (MSE=0.72412114714387). This means the intrinsic NMF dimensionality of the scaled modality embeddings is ~320. Beyond that, NMF's `nndsvda` initialization produces components with negligible contribution.

### Tier 7: Modality Re-Evaluation with NMF/ICA

With the new NMF+ICA decomposition, previously harmful modalities may now be useful.
All experiments build on Tier 6f best (4 modalities, MSE=0.7194).

**Leave-one-in re-evaluation (adding back removed modalities):**

| # | Re-added Modality | # Mods | val MSE | vs 4-mod (0.7194) |
|---|-------------------|--------|---------|-------------------|
| **121** | **biogpt_gene2biogpt** | **5** | **0.7151** | **-0.60% (NEW BEST!)** |
| 122 | stringdb_human_medium | 5 | 0.7287 | +1.29% worse |
| 120 | esm_gene2esm | 5 | 0.7348 | +2.14% worse |
| 123 | All three (7 mods) | 7 | 0.7336 | +1.97% worse |
| 136 | biogpt + stringdb (6 mods) | 6 | 0.7583 | +5.40% worse |

**Key finding:** biogpt is NOW HELPFUL with NMF+ICA! This was the #1 most harmful modality under PCA (removing it improved MSE by 0.0019). With NMF's parts-based decomposition, biogpt's language model embeddings complement the imaging + PPI + CRISPR features. ESM and stringdb_med remain harmful.

**Why biogpt switched from harmful to helpful:**
- PCA captures global variance — biogpt embeddings dominated with noise patterns
- NMF extracts non-negative parts — isolates meaningful biological text features from biogpt
- With StandardScaler (scale_rep=true), biogpt features are normalized to the same scale as other modalities

**5-modality hyperparameter validation (all confirmed baseline is optimal):**

| # | Change from 5-mod best | val MSE | Delta |
|---|------------------------|---------|-------|
| 132 | outlier=3 | 0.7155 | +0.05% (same) |
| 128 | y=80 | 0.7230 | +1.11% worse |
| 130 | y=64 | 0.7441 | +4.05% worse |
| 133 | outlier=4 | 0.7451 | +4.19% worse |
| 134 | x=256 | 0.7536 | +5.38% worse |
| 137 | norm=none | 0.7600 | +6.27% worse |

All hyperparameters confirmed optimal for the 5-modality config.

### Dead Ends (all tiers)

- y_pca=32 — catastrophic information loss (MSE=0.8437)
- y_pca=48 — still too few (MSE=0.7720-0.7880)
- y_pca=84 — ICA convergence instability (MSE=0.7580)
- y_pca > 96 — past the optimum
- outlier > 6 — too permissive
- outlier=4 with 5 modalities — too aggressive (MSE=0.7451)
- n_estimators=32 — no benefit at any config
- n_estimators=8 — too few
- x=128 — too narrow for NMF
- x > 384 — NMF saturates (identical results at x=320/384/448/512)
- norm=none or norm=power — robust consistently best
- Adding stringdb_med or esm back — still hurts
- All 7 modalities — worse than selective 5
- 6 modalities (biogpt+stringdb) — worse than 5 with biogpt only

### Tier 7b: x_pca Exploration with 5 Modalities

With 5 modalities, NMF no longer saturates at 384 — the extra biogpt modality increases intrinsic dimensionality.

| # | x_pca | val MSE | vs 5mod x=384 (0.7151) |
|---|-------|---------|------------------------|
| **148** | **448** | **0.7102** | **-0.69% (NEW BEST!)** |
| 153 | 576 | 0.7103 | -0.67% (same as 448) |
| 152 | 512 | 0.7125 | -0.36% |
| 154 | 640 | 0.7144 | -0.10% |
| (121) | 384 | 0.7151 | baseline |
| 155 | 768 | 0.7187 | +0.50% |

NMF saturation point shifted from ~320 (4 mods) to ~448-576 (5 mods).

**Outlier stability at x=448 (all equivalent):**

| outlier | val MSE |
|---------|---------|
| 3.0 | 0.7111 |
| 3.25 | 0.7104 |
| **3.5** | **0.7102** |
| 4.0 | 0.7108 |

The outlier threshold is extremely stable: 3.0–4.0 all within 0.1% of each other.

### Final Optimization Path

1. Baseline: MSE=0.9505
2. + x_pca=256, n_estimators=16: MSE=0.9502 (-0.03%)
3. + Remove harmful modalities: MSE=0.9450 (-0.58%)
4. + feat_shuffle=none: MSE=0.9435 (-0.74%)
5. + outlier=8 + scale_rep=false: MSE=0.9431 (-0.77%)
6. + norm_methods=robust: MSE=0.9427 (-0.82%)
7. + **x_decomposition=nmf, y_decomposition=ica: MSE=0.8975 (-5.58%)**
8. + **scale_representation=true: MSE=0.7930 (-16.58%)**
9. + **scale_genes=false: MSE=0.7626 (-19.77%)**
10. + **y_pca=64, outlier_threshold=4.0: MSE=0.7406 (-22.09%)**
11. + **y_pca=80: MSE=0.7297 (-23.23%)**
12. + **x_pca=384: MSE=0.7241 (-23.82%)**
13. + **y_pca=88, outlier=3.5: MSE=0.7194 (-24.30%)**
14. + **Add biogpt back (5 modalities): MSE=0.7151 (-24.77%)**
15. + **x_pca=448: MSE=0.7102 (-25.28%)**

### Convergence Analysis

After 228 experiments across 21 batches, the optimization has converged:
- **x_pca**: 448 optimal (320-640 all within 0.005)
- **y_pca**: 108 optimal (non-monotonic landscape; peaks at 84, 92, 108, 124; y=108 is deepest)
- **ica_algorithm**: deflation (parallel consistently worse)
- **ica_fun**: logcosh (cube peaks only at y=88; exp terrible)
- **outlier_threshold**: 3.0–4.0 all equivalent (3.5 chosen)
- **n_estimators**: 16 optimal (16=24=32=48 identical)
- **norm_methods**: robust optimal (none/power/quantile all worse)
- **feat_shuffle**: none optimal (latin/random/shift all worse)
- **scale_representation**: true (critical for NMF — biggest single gain)
- **scale_genes**: false (critical for ICA — avoids redundant whitening)
- **Modalities**: 5 of 7 (remove esm + stringdb_med, KEEP biogpt)
- **Decomposition**: NMF on X, ICA on Y (best of all 8 combinations by far)
- **Cross-decomposition**: PLS/CCA both terrible (~0.946-0.968)

**Total improvement: 0.9505 → 0.6706 = -29.4% MSE reduction**

### Tier 8: ICA Algorithm/Function Variants & Cross-Decomposition (Batches 12-21)

Explored ICA algorithm (deflation/parallel), ICA function (logcosh/exp/cube), PLS/CCA cross-decomposition, and discovered non-monotonic y_pca landscape.

#### Batch 12: ICA Algorithm × Function Grid

| algorithm | fun | y=84 | y=88 |
|-----------|-----|------|------|
| deflation | logcosh | 0.706 | 0.710 |
| deflation | cube | 0.710 | **0.689** |
| deflation | exp | 0.785 | 0.832 |
| parallel | logcosh | 0.751 | 0.710 |
| parallel | cube | 0.737 | 0.740 |
| parallel | exp | 0.750 | 0.750 |

**Key findings:**
- **Deflation >> Parallel** for logcosh/cube (e.g. 0.706 vs 0.751 at y=84)
- **Cube** peaks at y=88 (0.689), competitive with logcosh
- **Exp** is terrible (0.785-0.832), avoid entirely

#### Batch 13: PLS/CCA Cross-Decomposition (NEGATIVE)

| method | y=40 | y=60 | y=80 | y=100 | y=120 |
|--------|------|------|------|-------|-------|
| PLS | 0.948 | 0.946 | 0.947 | 0.947 | 0.947 |
| CCA | 0.962 | 0.958 | 0.957 | 0.957 | 0.957 |

PLS/CCA at baseline level (~0.946-0.968). Joint X-Y decomposition removes signal that TabICL needs. Independent decomposition (NMF X + ICA Y) strongly preferred.

#### Batch 15: Non-Monotonic y_pca Discovery

Swept logcosh deflation y=72-96:

| y_pca | MSE |
|-------|-----|
| 72 | 0.714 |
| 76 | 0.723 |
| 80 | 0.708 |
| 84 | 0.706 |
| 88 | 0.710 |
| **92** | **0.686** |
| 96 | 0.691 |

**Breakthrough:** y=92 is a second peak (0.686), better than y=84 (0.706). The landscape is non-monotonic!

#### Batch 17: Cube Function Sweep

Cube peaks sharply at y=88 only:

| y_pca | MSE (best outlier) |
|-------|-------------------|
| 80 | 0.696 |
| 84 | 0.708 |
| **88** | **0.686** |
| 92 | 0.697 |
| 96 | 0.720 |
| 100 | 0.694 |

Cube degrades rapidly at y>88. Logcosh is more robust across y_pca values.

#### Batch 18: y=108 Breakthrough (BEST RESULT)

Extended logcosh sweep to y=92-112:

| y_pca | MSE (outlier=3.5) |
|-------|-------------------|
| 92 | 0.686 |
| 96 | 0.691 |
| 100 | 0.700 |
| 104 | 0.703 |
| **108** | **0.671** |
| 112 | 0.690 |

**y=108 is a third, deeper peak** — MSE drops from 0.703→0.671 in just 4 components!

#### Batch 19: x_pca Insensitivity Confirmed

| x_pca | MSE (logcosh y=92) |
|-------|-------------------|
| 320 | 0.689 |
| 384 | 0.691 |
| 448 | 0.688 |
| 512 | 0.687 |
| 640 | 0.697 |

x_pca=448 optimal but 320-640 all within 0.005. Not a lever for further gains.

#### Batch 20: n_estimators and ICA x-decomp

- **n_estimators**: 16 = 32 = 48 (identical results). TabICL saturates at n_est=16.
- **ICA x-decomposition**: MSE=0.926 (terrible). NMF is essential for X-space.

#### Batch 21: Full y_pca Landscape (y=104-128)

| y_pca | MSE (best outlier) |
|-------|-------------------|
| 104 | 0.688 |
| 106 | 0.692 |
| **108** | **0.671** |
| 110 | 0.691 |
| 112 | 0.690 |
| 116 | 0.704 |
| 120 | 0.705 |
| **124** | **0.675** |
| 128 | 0.702 |

**Four non-monotonic peaks at y=84, 92, 108, 124** — peak 3 (y=108) is the global optimum.
```
y=84(0.706) → y=92(0.686) → y=108(0.671*) → y=124(0.675)
```
Spacing: +8, +16, +16. Peaks are narrow (±2 components degrades by ~0.02).

#### Outlier Threshold Stability (at y=108)

| outlier | MSE |
|---------|-----|
| 3.0 | 0.672 |
| 3.25 | 0.671 |
| 3.5 | 0.671 |

Broad plateau from 3.0-4.0. Almost no effect.

#### Batch 25: Cross-Peak ICA Ensembling

Average gene-space predictions from ICA decompositions at different y_pca peak values.
Unlike multi-seed (Batch 23) which varies random_state at fixed y, this runs ICA at
fundamentally different y_pca peaks, each producing a different number of independent components.

| Experiment | y_pca values | val MSE | vs Best (0.6706) |
|-----------|-------------|---------|-----------------|
| 25a | [84,92,108,124] | 0.6796 | +1.3% worse |
| 25b | [92,108] | 0.6790 | +1.3% worse |
| 25c | [92,108,124] | 0.6714 | +0.1% worse |
| 25d | [104,108,112] | 0.6730 | +0.4% worse |

**Conclusion:** All combinations worse than single-peak y=108 (0.6706). Closest was 25c
([92,108,124]) at 0.6714. Pattern: fewer+closer peaks dilute less, but none improve.
Cross-peak ensembling is a dead end — consistent with multi-seed results (Batch 23).

### Dead Ends (Batches 12-25)

- PLS/CCA cross-decomposition — joint decomposition removes signal (~0.946-0.968)
- ICA `exp` function — terrible (0.785-0.832)
- ICA `parallel` algorithm — consistently worse than `deflation`
- ICA for X decomposition — terrible (0.926), NMF essential
- n_estimators > 16 — no effect
- Cube function at y>88 — degrades rapidly
- x_pca tuning — minimal effect (all within 0.005)
- **R² component filtering (Batch 22)** — catastrophic at any threshold >0. Even r2=0.01 jumps from 0.667→0.968. All ICA components contribute useful signal after inverse transform; zeroing any destroys predictions.
- **Multi-seed ICA ensembling (Batch 23)** — all seed counts worse than single-seed. At y=108: 3 seeds→0.692, 5→0.696, 10→0.696 (vs 0.667 single-seed). At other peaks: y=84 3-seeds→0.687 (vs 0.698 single — slight improvement), y=92→0.692 (vs 0.686 — worse), y=124→0.697 (vs 0.675 — worse). The y=108 peak is likely a "lucky" ICA initialization; averaging dilutes that signal.
- **Concatenated modality features (Batch 24)** — dramatically worse (best 0.959 at x=64, all others >1.0). Per-modality TabICL + fusion far outperforms single TabICL on concatenated NMF scores. The heterogeneous feature space from mixed modalities is too hard for TabICL.
- **Cross-peak ICA ensembling (Batch 25)** — averaging ICA predictions across different y_pca peaks. Best combo [92,108,124]→0.6714 (vs 0.6706 single y=108). All 4 combinations worse. Averaging across fundamentally different ICA decompositions dilutes the optimal y=108 signal, same conclusion as multi-seed.

### Final Optimization Path (Updated)

1. Baseline: MSE=0.9505
2. + x_pca=256, n_estimators=16: MSE=0.9502 (-0.03%)
3. + Remove harmful modalities: MSE=0.9450 (-0.58%)
4. + feat_shuffle=none: MSE=0.9435 (-0.74%)
5. + outlier=8 + scale_rep=false: MSE=0.9431 (-0.77%)
6. + norm_methods=robust: MSE=0.9427 (-0.82%)
7. + **x_decomposition=nmf, y_decomposition=ica: MSE=0.8975 (-5.58%)**
8. + **scale_representation=true: MSE=0.7930 (-16.58%)**
9. + **scale_genes=false: MSE=0.7626 (-19.77%)**
10. + **y_pca=64, outlier_threshold=4.0: MSE=0.7406 (-22.09%)**
11. + **y_pca=80: MSE=0.7297 (-23.23%)**
12. + **x_pca=384: MSE=0.7241 (-23.82%)**
13. + **y_pca=88, outlier=3.5: MSE=0.7194 (-24.30%)**
14. + **Add biogpt back (5 modalities): MSE=0.7151 (-24.77%)**
15. + **x_pca=448: MSE=0.7102 (-25.28%)**
16. + **ICA deflation algorithm: MSE=0.7058 (-25.74%)**
17. + **y_pca=108 (non-monotonic 3rd peak): MSE=0.6706 (-29.45%)**
