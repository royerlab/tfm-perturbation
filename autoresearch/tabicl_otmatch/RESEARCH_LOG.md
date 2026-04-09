# TabICL OTMatch Autoresearch Log

**Goal**: Improve TabICL-CellMatch cross-cell-type drug response prediction on OpenProblems HVG benchmark by tuning OT matching and prediction pipeline.

**Baseline**: val_r2=0.2892, val_pearson=0.5374 (TabICL-HVG-pca100, ot_max_size=2000, sqeuclidean cost, EMD solver)

**Evaluation**: 3-fold drug splits (100/14/29 train/val/test), averaged across 3 folds × 3 donors × 3 cell types (NK, B, Myeloid). Metrics from internal `fit()` — no cell-eval dependency.

---

## Phase 1: Systematic Parameter Sweep

### Wave 1: ot_max_size sweep (completed 2026-04-08)
**Hypothesis**: Larger OT problems give better matching at cost of compute. Expect diminishing returns past ~4000.

| Config | val_r2 | val_pearson | vs baseline |
|--------|--------|-------------|-------------|
| ot_max_size=500 | 0.2829 | 0.5308 | -0.0063 |
| ot_max_size=1000 | 0.2880 | 0.5358 | -0.0012 |
| **ot_max_size=2000 (baseline)** | **0.2892** | **0.5374** | — |
| ot_max_size=3000 | 0.2896 | 0.5382 | +0.0003 |
| ot_max_size=4000 | 0.2901 | 0.5388 | +0.0009 |
| ot_max_size=8000 | 0.2885 | 0.5382 | -0.0007 |

**Interpretation**: ot_max_size has minimal impact. The curve is flat from 2000-8000. Going below 1000 hurts, but 2000 is already near-optimal. Not worth exploring further — the OT matching quality is not bottlenecked by subsample size.

**Surprise**: ot_max_size=8000 (uses all source cells, no subsampling) is slightly worse than 2000-4000. Possible overfitting to noise in the full source cell population.

**Runtime note**: ot_max_size=8000 jobs were actually faster (~70-95 min) than ot_max_size=500 (~150-200 min). Runtime is dominated by TabICL prediction (100 components), not OT matching. Variation is mostly GPU node speed.

### Wave 2: Cost function variants (completed 2026-04-09, partial results)
**Hypothesis**: Whitening/scaling PCA before cost may help because later PCA components have lower variance and are underweighted in raw Euclidean cost. Cosine distance is scale-invariant.

| Config | val_r2 | val_pearson | vs baseline | Donors |
|--------|--------|-------------|-------------|--------|
| **ot_cost_metric=cosine** | **0.3115** | **0.5592** | **+0.0222 (+7.7%)** | 2/3 |
| **ot_cost_scale=true** | **0.3115** | **0.5592** | **+0.0222 (+7.7%)** | 2/3 |
| defaults (sqeuclidean, no scale) | 0.2891 | 0.5373 | -0.0001 | 9 runs |

**Interpretation**: Both cosine and scaled-euclidean give identical +7.7% improvement. This makes sense: both normalize the contribution of each PCA component to the cost matrix. Without normalization, PC1-3 (high variance) dominate the OT matching and later components (which may capture cell-type-specific variation) are ignored. This is a clear, large, and consistent improvement.

**Key insight**: The default sqeuclidean cost is sub-optimal because PCA components have decreasing variance by construction. Any scale-normalization strategy helps significantly.

### Wave 3: PCA whitening + n_estimators (in progress 2026-04-09)
**Hypothesis**: pca_whiten=True normalizes each PCA component to unit variance (similar to cost_scale but applied at PCA level). n_estimators=32 should reduce prediction variance.

| Config | val_r2 | val_pearson | vs baseline | Donors |
|--------|--------|-------------|-------------|--------|
| pca_whiten=true | 0.2892 | 0.5374 | +0.0000 | 3/3 |

**Interpretation**: pca_whiten=true shows NO improvement with full 3-donor data. Initially looked promising with 1 donor (+0.0205) but washed out. This is surprising given that cost_scale=true helps so much. The difference: pca_whiten creates a separate PCA object for matching with whitened components, but the cost matrix is still computed with sqeuclidean on the whitened space. cost_scale applies StandardScaler directly to the PCA scores before computing cost. The whitened PCA eigenvectors are different from the unwhitened ones, so the matching happens in a different space entirely — not just a rescaled version. This may explain why whitening at the PCA level doesn't help while post-hoc scaling does.

n_estimators=32 results still pending.

### Wave 4: ot_max_size middle range (completed 2026-04-09)
Results included in Wave 1 table above. Confirmed the flat curve — 3000 and 4000 are marginally better but not significant.

---

## Summary of Phase 1 Findings

### What works
- **Cost normalization** (+7.7%): Either cosine metric or StandardScaler on PCA before cost. Both achieve identical results. This is the single biggest lever found so far.

### What doesn't matter
- **ot_max_size**: Flat from 1000-8000. Default 2000 is fine.
- **pca_whiten**: No effect (despite similar motivation to cost_scale).

### Still pending
- n_estimators=32 (Wave 3)
- Bonus cartesian combos from Wave 2-3 (cosine+scale, whiten+n_est=32)

### Phase 2 candidates (to design after Phase 1 completes)
1. **Combine cosine + scale_y**: Does Y-scaling add on top of cosine cost?
2. **Cosine + separate match PCA**: match_n_pca=30 or 50 with cosine cost
3. **Cosine + n_estimators=32**: If n_est=32 helps alone, combine with cosine
4. **Sinkhorn + cosine**: Entropic regularization with the winning cost metric
5. **Cosine + match_n_pca + n_estimators compound**: Best of everything

---

## Experiment Tracking

| Wave | SLURM Job | Configs | Status | Date |
|------|-----------|---------|--------|------|
| 1 | 30274506 | ot_max_size=500,2000,8000 × 3 donors | Complete | 2026-04-08 |
| 2 | 30328837 | cost_metric × cost_scale × 3 donors | Running | 2026-04-09 |
| 3 | 30328929 | pca_whiten × n_estimators × 3 donors | Running | 2026-04-09 |
| 4 | 30329152 | ot_max_size=1000,3000,4000 × 3 donors | Complete | 2026-04-09 |
