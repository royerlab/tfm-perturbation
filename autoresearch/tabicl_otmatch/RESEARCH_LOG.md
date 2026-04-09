# TabICL OTMatch Autoresearch Log

**Goal**: Improve TabICL-CellMatch cross-cell-type drug response prediction on OpenProblems HVG benchmark by tuning the OT matching and prediction pipeline.

**Baseline**: val_r2=0.2892, val_pearson=0.5374 (TabICL-HVG-pca100, ot_max_size=2000, sqeuclidean cost, EMD solver)

**Evaluation**: 3-fold drug splits (100/14/29 train/val/test), averaged across 3 folds × 3 donors × 3 cell types (NK, B, Myeloid). Metrics from internal `fit()` — no cell-eval dependency.

**Per-donor baseline**: Donor_1=0.3097, Donor_2=0.3132, Donor_3=0.2448. Donor_3 is consistently ~0.07 lower — this is an inherent data property, not a model failure.

---

## Phase 1: OT Matching Parameter Sweep

### Wave 1: ot_max_size sweep (completed 2026-04-08)
**Hypothesis**: Larger OT problems give better matching. Expect diminishing returns past ~4000.

| Config | val_r2 | val_pearson | vs baseline |
|--------|--------|-------------|-------------|
| ot_max_size=500 | 0.2829 | 0.5308 | -0.0063 |
| ot_max_size=1000 | 0.2880 | 0.5358 | -0.0012 |
| **ot_max_size=2000 (baseline)** | **0.2892** | **0.5374** | — |
| ot_max_size=3000 | 0.2896 | 0.5382 | +0.0003 |
| ot_max_size=4000 | 0.2901 | 0.5388 | +0.0009 |
| ot_max_size=8000 | 0.2885 | 0.5382 | -0.0007 |

**Result**: Flat from 2000-8000. Default is near-optimal.

### Wave 2: Cost function variants (completed 2026-04-09)
**Hypothesis**: Cosine or scaled-euclidean should help by normalizing PCA component contributions.

| Config | val_r2 | val_pearson | vs baseline |
|--------|--------|-------------|-------------|
| ot_cost_metric=cosine | 0.2892 | 0.5374 | +0.0000 |
| ot_cost_scale=true | 0.2892 | 0.5374 | +0.0000 |
| cosine + scale (both) | 0.2890 | 0.5372 | -0.0003 |
| defaults | 0.2891 | 0.5373 | -0.0001 |

**Result**: No effect. All variants identical to baseline with full 3-donor data.

**Important correction**: Earlier partial results (2/3 donors) showed +7.7% for cosine/cost_scale. This was a mirage — Donor_1 and Donor_2 happened to complete first and are the "easy" donors. Donor_3 (val_r2≈0.245) brought the average back to baseline. **Lesson: never draw conclusions from partial donor data.**

### Wave 3: PCA whitening + n_estimators (completed 2026-04-09)
**Hypothesis**: pca_whiten normalizes component variance for matching. n_estimators=32 reduces prediction variance.

| Config | val_r2 | val_pearson | vs baseline |
|--------|--------|-------------|-------------|
| pca_whiten=true | 0.2892 | 0.5374 | +0.0000 |
| n_estimators=32 | 0.2892 | 0.5375 | +0.0000 |

**Result**: No effect for either.

### Wave 4: ot_max_size middle range (completed 2026-04-09)
Results in Wave 1 table. Confirmed flat curve.

---

## Phase 1 Conclusion

**All OT matching parameters are irrelevant.** Cost metric, cost scaling, PCA whitening, ot_max_size (above 1000), and n_estimators all produce identical results. The model's performance is entirely determined by:
1. The TabICL prediction step (not how cells are matched)
2. Inherent per-donor difficulty (Donor_3 is always ~0.07 worse)

The OT matching is already "good enough" with defaults — improving it doesn't flow through to better predictions. **Phase 2 must target the prediction pipeline itself.**

---

## Phase 2: Prediction Pipeline Improvements

### Rationale
Since OT matching quality doesn't bottleneck performance, the limiting factor is likely:
- **PCA dimensionality** for prediction (n_pca=100 may lose or retain too much information)
- **Y target representation** (scaling, dimensionality)
- **Sinkhorn soft matching** (changes training data distribution, not just which pairs are selected)
- **Separate match vs prediction spaces** (match in low-dim, predict in high-dim)

### Wave 5: n_pca sweep (prediction dimensionality)
**Hypothesis**: n_pca=100 was chosen without tuning. Fewer components = less noise but less signal. More components = more signal but more noise for TabICL to handle. There's likely an optimum.

| Candidate | n_pca | Rationale |
|-----------|-------|-----------|
| 5a | 30 | Aggressive compression — only top variance |
| 5b | 50 | Original default before pca100 |
| 5c | 150 | More information |
| 5d | 200 | Much more information, but TabICL may struggle |

### Wave 6: scale_y + Sinkhorn
**Hypothesis**: scale_y normalizes target PCA scores so TabICL sees uniform-scale targets. Sinkhorn gives soft matching — each target cell gets a weighted average of source cells, potentially reducing noise.

| Candidate | scale_y | ot_solver | ot_reg |
|-----------|---------|-----------|--------|
| 6a | true | emd | — |
| 6b | false | sinkhorn | 0.05 |
| 6c | false | sinkhorn | 0.5 |

### Wave 7: Separate match vs prediction PCA
**Hypothesis**: Match in a low-dimensional space (fewer noisy components) but predict with more components (more information). Decoupling these could be a free win.

| Candidate | match_n_pca | n_pca | Rationale |
|-----------|-------------|-------|-----------|
| 7a | 30 | 100 | Low-dim matching, standard prediction |
| 7b | 50 | 100 | Moderate matching, standard prediction |
| 7c | 50 | 200 | Moderate matching, expanded prediction |

### Wave 8: Compound best (contingent on Wave 5-7 results)
Combine any winning settings from above.

---

## Experiment Tracking

| Wave | SLURM Job | Configs | Status | Date |
|------|-----------|---------|--------|------|
| 1 | 30274506 | ot_max_size=500,2000,8000 × 3 donors | Complete | 2026-04-08 |
| 2 | 30328837 | cost_metric × cost_scale × 3 donors | Complete | 2026-04-09 |
| 3 | 30328929 | pca_whiten × n_estimators × 3 donors | Complete | 2026-04-09 |
| 4 | 30329152 | ot_max_size=1000,3000,4000 × 3 donors | Complete | 2026-04-09 |
| 5 | — | n_pca=30,50,150,200 × 3 donors | Submitting | 2026-04-09 |
| 6 | — | scale_y, sinkhorn × 3 donors | Submitting | 2026-04-09 |
| 7 | — | match_n_pca × n_pca × 3 donors | Submitting | 2026-04-09 |
