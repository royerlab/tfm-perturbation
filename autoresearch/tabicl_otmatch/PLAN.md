# TabICL OTMatch Improvement Campaign

**Goal**: Improve TabICL-CellMatch prediction quality on the OpenProblems HVG benchmark by tuning the OT matching and prediction pipeline.

**Dataset**: OpenProblems HVG (5k genes), 3 donors, 3 target cell types (NK, B, Myeloid), source = T cells, 143 active drugs

---

## Evaluation Strategy

### Drug-level train/val/test splits
The model itself (OT matching + TabICL) is trained on **control cells only** and is drug-agnostic. Drugs are evaluation units — we predict target drug expression from source drug expression and measure R²/Pearson on pseudobulk logFC.

**Split**: 3 folds, each with 70% train / 10% val / 20% test drugs (stratified random, seed=42).

| Fold | Train drugs | Val drugs | Test drugs |
|------|------------|-----------|------------|
| 0 | ~100 | ~14 | ~29 |
| 1 | ~100 | ~14 | ~29 |
| 2 | ~100 | ~14 | ~29 |

**Drug splits are fixed** across all experiments (generated once, saved to `autoresearch/tabicl_otmatch/drug_splits.json`). Every run evaluates all drugs but reports train/val/test metrics separately.

### Metrics
- **Primary (for model selection)**: mean val R² and val Pearson across folds, donors, and cell types
- **Secondary (for final reporting)**: test R², test Pearson (only looked at for the final best config)

These are the metrics already computed inside `fit()` — no cell-eval needed.

### Baseline
Current TabICL-HVG-pca100 OT results will be re-evaluated with the same splits to establish a baseline.

---

## Axis 1: OT Matching Parameters

### 1a. `ot_max_size` sweep
Currently capped at 2000 source cells. Donors have 4,696–6,631 source control cells.

| Experiment | ot_max_size | Rationale |
|------------|-------------|-----------|
| A1 | 500 | Aggressive downsample — how bad does it get? |
| A2 | 1000 | Half current |
| A3 | 2000 | Baseline (current) |
| A4 | 4000 | Use most/all source cells |
| A5 | 8000 | Full dataset (no cap) |

**Hypothesis**: Larger OT problems give better matching at the cost of compute. Expect diminishing returns past ~4000.

### 1b. Entropic OT (Sinkhorn)
Replace exact `ot.emd` with `ot.sinkhorn` (regularized). Softer matching may produce better-distributed paired training data.

| Experiment | Solver | Regularization (epsilon) |
|------------|--------|------------------------|
| B1 | sinkhorn | 0.01 |
| B2 | sinkhorn | 0.05 |
| B3 | sinkhorn | 0.1 |
| B4 | sinkhorn | 0.5 |

**Hypothesis**: Small epsilon approximates exact OT. Larger epsilon produces more diffuse plans — may help by averaging over more cell pairs but could also dilute signal. The transport plan will no longer be sparse, so we need a strategy to extract pairs (e.g., top-k per target cell, or sample proportional to transport weights).

### 1c. Cost function
Currently: squared Euclidean on raw PCA scores.

| Experiment | Cost | Notes |
|------------|------|-------|
| C1 | sqeuclidean | Baseline (current) |
| C2 | cosine | Angular distance, scale-invariant |
| C3 | sqeuclidean + StandardScaler | Whiten PCA before cost computation |

**Hypothesis**: Whitening PCA (C3) may help because PCA components have decreasing variance — later components are underweighted in Euclidean cost. Cosine distance ignores magnitude, focusing on expression profile shape.

---

## Axis 2: PCA Configuration for Matching

### 2a. Separate matching vs prediction PCA
Currently: same `n_pca` for both matching (cost matrix) and prediction (TabICL target).

| Experiment | match_pca | pred_pca | Rationale |
|------------|-----------|----------|-----------|
| D1 | 30 | 100 | Fewer components for matching (less noise), more for prediction |
| D2 | 50 | 100 | Moderate matching, full prediction |
| D3 | 100 | 100 | Baseline (current) |
| D4 | 100 | 50 | Full matching, compressed prediction |
| D5 | 100 | 200 | Full matching, expanded prediction |

**Hypothesis**: Matching quality may benefit from fewer PCA components (more robust, less noise), while prediction benefits from more (more information). Decoupling them could be a free win.

### 2b. Whitened PCA for matching
Apply `whiten=True` in PCA before computing OT cost. This normalizes each component to unit variance.

| Experiment | PCA whiten | Notes |
|------------|-----------|-------|
| E1 | False | Baseline |
| E2 | True | Whitened PCA for cost, unwhitened for TabICL input |

**Hypothesis**: Whitening prevents high-variance PC1-3 from dominating the OT cost, giving more weight to later components that may capture cell-type-specific variation.

---

## Axis 3: Prediction Improvements

### 3a. Weighted regression from OT plan
Instead of treating matched pairs equally, use the OT transport weights to weight TabICL training samples.

| Experiment | Weighting | Notes |
|------------|-----------|-------|
| F1 | Uniform | Baseline (current) |
| F2 | OT transport weights | Weight each (src, tgt) pair by its transport mass |

**Implementation note**: TabICL may not support sample weights natively. Could duplicate samples proportional to weight, or switch to CatBoost which does support `sample_weight`.

### 3b. TabICL n_estimators
Default is 8. More estimators = ensemble averaging = smoother predictions.

| Experiment | n_estimators |
|------------|-------------|
| G1 | 4 |
| G2 | 8 (baseline) |
| G3 | 16 |
| G4 | 32 |

**Hypothesis**: More estimators should reduce variance, potentially improving R² at cost of runtime.

### 3c. StandardScaler on Y
Currently: StandardScaler on X (source PCA) only. Scaling Y (target PCA) could help TabICL.

| Experiment | Scale Y | Notes |
|------------|---------|-------|
| H1 | No | Baseline |
| H2 | Yes | StandardScaler on target PCA components |

---

## Axis 4: Matching Strategy Variants

### 4a. Drug-aware matching
Currently: match on control cells only. Alternative: include drug-perturbed source cells to build a richer matching.

| Experiment | Strategy | Notes |
|------------|----------|-------|
| I1 | Control-only OT | Baseline |
| I2 | Per-drug OT | Match source drug cells to target control cells per drug (larger matching problem per drug) |

**Hypothesis**: Per-drug matching could capture drug-specific cell state changes but is much more expensive and may overfit.

### 4b. k-NN + OT hybrid
Use k-NN to pre-filter candidate matches, then run OT on the restricted set.

| Experiment | Strategy | Notes |
|------------|----------|-------|
| J1 | Full OT | Baseline |
| J2 | k=10 NN filter then OT | Restrict OT to k nearest neighbors per target cell |

---

## Prioritized Execution Order

**Phase 1 — Low-hanging fruit (high expected impact, easy to implement)**
1. **1a**: `ot_max_size` sweep (just config changes)
2. **2b + 1c.C3**: Whitened PCA / scaled PCA for matching (small code change)
3. **3b**: n_estimators sweep (just config changes)

**Phase 2 — Moderate effort, promising**
4. **2a**: Separate matching vs prediction PCA (code change to support two PCA objects)
5. **1b**: Entropic OT (code change in `_match_ot`, need pair extraction from dense plan)
6. **3c**: Scale Y (small code change)

**Phase 3 — Exploratory**
7. **3a**: Weighted regression (depends on TabICL/CatBoost weight support)
8. **4a**: Drug-aware matching (larger code change)
9. **4b**: k-NN + OT hybrid (moderate code change)

---

## Implementation Notes

- Code changes go in `src/ops_multi_modal/models/transcriptomics/tabicl_cellmatch.py`
- New config variants in `experiments/configs/model/transcriptomics/`
- Drug splits saved to `autoresearch/tabicl_otmatch/drug_splits.json`
- Results tracked in `autoresearch/tabicl_otmatch/results.tsv` with columns:
  - `exp_id`, `batch`, `key_params`, `val_r2`, `val_pearson`, `test_r2`, `test_pearson`, `status`, `run_dir`
- All runs use the same 3-fold drug splits; metrics are averaged across folds, donors, and cell types
- No cell-eval needed — use internal R²/Pearson from `fit()`
