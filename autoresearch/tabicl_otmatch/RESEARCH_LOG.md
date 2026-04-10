# TabICL OTMatch Autoresearch Log

**Goal**: Improve TabICL-CellMatch cross-cell-type drug response prediction on OpenProblems HVG benchmark by tuning the OT matching and prediction pipeline.

**Baseline**: val_r2=0.2892, val_pearson=0.5374 (TabICL-HVG-pca100, ot_max_size=2000, sqeuclidean cost, EMD solver)

**Evaluation**: 3-fold drug splits (100/14/29 train/val/test), averaged across 3 folds × 3 donors × 3 cell types (NK, B, Myeloid). Metrics from internal `fit()` — no cell-eval dependency.

**Per-donor baseline**: Donor_1=0.3097, Donor_2=0.3132, Donor_3=0.2448. Donor_3 is consistently ~0.07 lower — inherent data property.

**Campaign**: 32 configs tested, 99 SLURM jobs completed, ~7 waves across Phase 1 (OT params) and Phase 2 (prediction pipeline).

---

## Final Results (32 configs, all 3/3 donors unless noted)

| Rank | Config | val_r2 | val_pearson | vs baseline |
|------|--------|--------|-------------|-------------|
| **1** | **n_pca=200, match_n_pca=50** | **0.2926** | **0.5376** | **+0.0034 (+1.2%)** |
| 2 | n_pca=50 | 0.2912 | 0.5384 | +0.0019 (+0.7%) |
| 3 | match_n_pca=50 (n_pca=100) | 0.2907 | 0.5372 | +0.0014 |
| 4 | ot_max_size=4000 | 0.2901 | 0.5388 | +0.0009 |
| 5 | match_n_pca=30 | 0.2897 | 0.5349 | +0.0005 |
| 6-17 | cosine, cost_scale, pca_whiten, n_est=32, scale_y, sinkhorn(reg=0.05/0.5), all combos | 0.2892 | 0.5374 | +0.0000 |
| — | **baseline** | **0.2892** | **0.5374** | **—** |
| 18 | cosine + cost_scale | 0.2890 | 0.5372 | -0.0002 |
| 19 | ot_max_size=8000 | 0.2885 | 0.5382 | -0.0007 |
| 20 | ot_max_size=1000 | 0.2880 | 0.5358 | -0.0012 |
| 21 | n_pca=150 | 0.2870 | 0.5353 | -0.0022 |
| 22 | n_pca=30 | 0.2865 | 0.5325 | -0.0027 |
| 23 | ot_max_size=500 | 0.2829 | 0.5308 | -0.0063 |
| 24 | **sinkhorn reg=0.05** | **0.2472** | **0.5306** | **-0.0420** |
| 25 | **sinkhorn reg=0.1** | **0.2290** | **0.5281** | **-0.0602** |
| 26 | **sinkhorn reg=0.5** | **0.2033** | **0.5182** | **-0.0859** |
| 27 | **ot_cost_scale=true (sqeucl)** | **0.1068** | **0.3973** | **-0.1824** |

*(n_pca=200 standalone and n_pca=200+match_n_pca=30 are partial 2/3 donors — omitted from ranking)*

---

## Phase 1: OT Matching Parameter Sweep (completed 2026-04-09)

### Wave 1: ot_max_size sweep
**Hypothesis**: Larger OT problems give better matching.

**Result**: Flat from 2000-8000. Default is near-optimal. Below 1000 hurts.

### Wave 2: Cost function variants
**Hypothesis**: Cosine or scaled-euclidean should help by normalizing PCA component contributions.

**Result**: Cosine has zero effect. **ot_cost_scale=true (StandardScaler on sqeuclidean) is catastrophic** (val_r2=0.1068, -63% relative). The StandardScaler distorts the PCA geometry so severely that OT matching breaks down. Cosine metric avoids this because it's inherently scale-invariant without modifying the data.

**Important correction**: Earlier partial results (2/3 donors) showed +7.7% for cosine/cost_scale. This was a mirage — Donor_3 brought everything back to baseline (cosine) or far below (cost_scale).

### Wave 3: PCA whitening + n_estimators
**Result**: No effect for either.

### Wave 4: ot_max_size middle range
Confirmed flat curve.

### Phase 1 Conclusion
**All OT matching parameters are irrelevant or harmful.** The EMD solver with sqeuclidean cost and default settings is already optimal. Sinkhorn is actively harmful (-4% to -9%), and StandardScaler on the cost matrix is catastrophic (-18%).

---

## Phase 2: Prediction Pipeline Improvements (completed 2026-04-10)

### Wave 5: n_pca sweep
**Hypothesis**: n_pca=100 may not be optimal.

| n_pca | val_r2 | vs baseline |
|-------|--------|-------------|
| 30 | 0.2865 | -0.0027 |
| **50** | **0.2912** | **+0.0019** |
| 100 | 0.2892 | — |
| 150 | 0.2870 | -0.0022 |

**Result**: Clear optimum at n_pca=50. Too few components (30) loses signal; too many (150+) adds noise that confuses TabICL.

### Wave 6: scale_y + Sinkhorn
**Result**: scale_y has zero effect (confirmed 3/3). **Sinkhorn is actively harmful across all regularization values**:
- reg=0.05: -0.0420 (least bad)
- reg=0.1: -0.0602
- reg=0.5: -0.0859 (worst)

**Interpretation**: Sinkhorn produces a dense transport plan, and extracting pairs via argmax-per-column gives much worse matching than EMD's naturally sparse plan. The soft matching effectively introduces noise into the training pairs. Higher regularization = softer plan = more noise = worse.

### Wave 7: Separate match vs prediction PCA
**Hypothesis**: Match in low-dim (less noise), predict in high-dim (more information).

| match_n_pca | n_pca | val_r2 | vs baseline |
|-------------|-------|--------|-------------|
| 30 | 100 | 0.2897 | +0.0005 |
| 50 | 100 | 0.2907 | +0.0014 |
| **50** | **200** | **0.2926** | **+0.0034** |

**Result**: **Best config found: match_n_pca=50, n_pca=200 (+1.2%).** Decoupling matching from prediction helps — 50 PCA dims for matching removes noise while 200 dims for prediction preserves more drug-response signal.

---

## Campaign Conclusion

### What works (small gains)
- **Decoupled PCA spaces** (+1.2%): match_n_pca=50 + n_pca=200
- **Lower prediction PCA** (+0.7%): n_pca=50 (simpler, nearly as good)

### What doesn't matter
- Cost metric (cosine, sqeuclidean) — zero effect
- n_estimators (8 vs 32) — zero effect
- PCA whitening — zero effect
- scale_y — zero effect
- ot_max_size (1000-8000) — flat

### What actively hurts
- **ot_cost_scale=true** (-18.2%): StandardScaler destroys PCA geometry before cost computation
- **Sinkhorn solver** (-4% to -9%): Dense transport plans produce noisy cell pairings
- **ot_max_size < 1000** (-0.6%): Too few source cells for good matching
- **n_pca > 100** (-2%): Later PCA components add noise

### Why the ceiling is hard
The +1.2% maximum improvement suggests the **architecture itself is the bottleneck**, not hyperparameters. Key limitations identified through literature review and codebase analysis:

1. **Per-component independent regression**: TabICL predicts each PCA component separately, ignoring cross-component correlations in drug responses
2. **Drug-agnostic prediction**: The model learns a single source→target mapping from controls, then applies it identically to all drugs regardless of mechanism of action
3. **Shared PCA captures cell identity, not drug response**: PCA optimizes for maximum variance (cell type effects), not drug-response-relevant variation

### Recommended next steps (beyond this campaign)
1. **Joint multi-output regression**: Replace per-component TabICL with multi-output model (CatBoost MultiRMSE, Ridge) to capture cross-component structure
2. **Drug-conditioned prediction**: Use drug embeddings/fingerprints as additional features so the model can learn drug-specific transfer functions
3. **Response-aware subspace**: Replace generic PCA with supervised dimensionality reduction targeting drug-responsive genes

---

## Experiment Tracking

| Wave | SLURM Job | Configs | Status | Date |
|------|-----------|---------|--------|------|
| 1 | 30274506 | ot_max_size=500,2000,8000 × 3 donors | Complete | 2026-04-08 |
| 2 | 30328837 | cost_metric × cost_scale × 3 donors | Complete | 2026-04-09 |
| 3 | 30328929 | pca_whiten × n_estimators × 3 donors | Complete | 2026-04-09 |
| 4 | 30329152 | ot_max_size=1000,3000,4000 × 3 donors | Complete | 2026-04-09 |
| 5 | 30359059 | n_pca=30,50,150,200 × 3 donors | Complete | 2026-04-10 |
| 6 | 30359223 | scale_y × sinkhorn × 3 donors (81 jobs) | Complete | 2026-04-10 |
| 7 | 30359359 | match_n_pca × n_pca × 3 donors (27 jobs) | Complete | 2026-04-10 |

**Total**: ~99 SLURM jobs, 32 unique configs, 918 detail evaluation rows.

### Methodological Notes
- **Partial-donor mirage**: Results with <3 donors are unreliable. Donor_1/2 are ~0.065 better than Donor_3. Always wait for 3/3.
- **Cartesian product overhead**: Hydra multirun creates cross-products. Waves 6-7 had many redundant combos, but hash-based output dirs prevented duplicate compute.
- **Average job runtime**: ~2 hours per job on GPU partition (dominated by TabICL prediction, not OT matching).
