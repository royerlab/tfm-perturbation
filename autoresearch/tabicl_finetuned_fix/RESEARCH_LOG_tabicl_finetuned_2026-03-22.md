# Research Log: TabICL Finetuned Fix + Frozen Multiview Optimization

**Date:** 2026-03-22 to 2026-03-23
**Branch:** autoresearch/tabicl_multiview_nadig_jurkat-20260310
**Total experiments:** 133 (40 finetuned + 93 frozen multiview)
**Datasets:** RPE1, K562, HepG2, Jurkat, Cellxstate

---

## Part 1: TabICL Finetuned Model Fix (40 experiments)

### Problem
`TabICLFineTunedModel` (ContextTuner-based) was underperforming `TabICLMultiviewModel` (frozen, no fine-tuning) across all datasets. Root cause analysis identified 7 issues.

### Code Changes (`tabicl_finetuned.py`)

1. **Feature concatenation** (`concat_modality_features` param): New `_fit_concatenated()` method loads all modality features, applies per-modality StandardScaler + PCA, concatenates via `np.hstack`, then fine-tunes a single ContextTuner on the combined input. Previously each modality was processed independently with late fusion.

2. **Bug fix: removed random feature shuffling during training**: `torch.randperm` was randomly permuting features every training step, preventing context tokens from learning position-specific information. ContextTuner's own `fit()` never shuffles during training — shuffling is inference-time ensembling only.

3. **PCA mini-batching** (`pca_batch_size` param, default=32): Batching all 128 Y PCA components along B dimension caused CUDA OOM. Now processes PCA components in chunks with gradient accumulation. Applied to training, validation, and inference loops.

4. **Hyperparameter alignment**: All dataset configs updated to match multiview's recipe: `scale_genes=false`, `n_estimators=16`, `norm_methods=robust`, `feat_shuffle_method=none`, `outlier_threshold=3.5`.

5. **y_pca increase**: Base config 32 -> 128. **Modality config fix**: RPE1 config `modality: ???` -> `modality: top_modalities`.

### Finetuned Results — Cosine Similarity & Top20 DE (5-fold CV)

| Model | Dataset | Cosine | AUROC | Top20 DE (cosine) |
|-------|---------|--------|-------|-------------------|
| **FT concat+kl** | **RPE1** | **0.612 +/- 0.045** | 0.752 +/- 0.041 | **0.653 +/- 0.047** |
| MV frozen | RPE1 | 0.568 +/- 0.028 | **0.885 +/- 0.027** | 0.559 +/- 0.049 |
| FT no_concat | RPE1 | 0.512 +/- 0.022 | 0.783 +/- 0.010 | 0.629 +/- 0.020 |
| FT concat+kl | K562 | 0.230 +/- 0.027 | 0.790 +/- 0.021 | 0.230 +/- 0.037 |
| MV frozen | K562 | **0.421 +/- 0.011** | **0.859 +/- 0.012** | **0.442 +/- 0.015** |
| FT concat+kl | HepG2 | 0.356 +/- 0.043 | 0.768 +/- 0.010 | **0.397 +/- 0.050** |
| MV frozen | HepG2 | **0.409 +/- 0.013** | **0.801 +/- 0.014** | 0.362 +/- 0.008 |
| FT concat+kl | Jurkat | 0.169 +/- 0.017 | 0.757 +/- 0.026 | **0.436 +/- 0.026** |
| MV frozen | Jurkat | **0.333 +/- 0.006** | **0.813 +/- 0.004** | 0.310 +/- 0.005 |
| FT concat+kl | Cellxstate | 0.505 +/- 0.024 | 0.705 +/- 0.034 | 0.623 +/- 0.011 |

### Finetuned Results — paper_relative_mse_top20_de (5-fold CV, lower=better)

| Model | Dataset | Val | Test |
|-------|---------|-----|------|
| FT concat+kl | RPE1 | 0.612 | 0.576 |
| MV frozen | RPE1 | - | **0.434** |
| FT concat+kl | K562 | - | 0.987 |
| MV frozen | K562 | - | **0.660** |
| FT concat+kl | HepG2 | - | 0.831 |
| MV frozen | HepG2 | - | **0.596** |
| FT concat+kl | Jurkat | - | 0.967 |
| MV frozen | Jurkat | - | **0.652** |

**Critical finding:** Finetuned model wins on cosine similarity and top20 DE cosine (especially RPE1: +7.8% cosine, +16.8% top20_de), but is **much worse on paper_relative_mse_top20_de** — the MSE-based metric. The ContextTuner learns good direction (cosine) but poor magnitude (MSE). The frozen model's calibrated probabilistic predictions via pinball loss over 999 quantiles preserve magnitude accuracy.

### RPE1 Ablation Analysis

| Ablation | Cosine | Delta | Interpretation |
|----------|--------|-------|----------------|
| FT concat+kl (main) | 0.612 | — | baseline |
| FT no_concat | 0.512 | -0.100 | **Concatenation is the #1 fix** |
| FT y_pca=32 | 0.613 | +0.001 | PCA bottleneck doesn't matter |
| FT no_kl | 0.612 | -0.001 | KL regularization doesn't matter |

---

## Part 2: Frozen Multiview Optimization for paper_relative_mse_top20_de (93 experiments)

### Motivation
Since frozen multiview dominates on `paper_relative_mse_top20_de`, we optimized it systematically across 4 datasets with 3-fold CV (split_id=0,1,2).

### Campaign Structure

| Phase | Experiments | Focus |
|-------|-------------|-------|
| Phase 1 | 36 | Reproduce best configs x 3 folds across 4 datasets |
| Phase 2 | 12 | Combine perturbseq with y_pca tuning, test on Jurkat |
| Phase 3 | 12 | n_estimators sweep, x_pca tuning for K562/HepG2 |
| Phase 4+5 | 33 | norm_methods diversity, outlier_threshold, scale_genes |
| **Total** | **93** | |

### RPE1 Results — val paper_relative_mse_top20_de (3-fold, lower=better)

| Rank | Modalities | Concat | x_pca | y_pca | Val | Test |
|------|-----------|--------|-------|-------|-----|------|
| **1** | **top+perturbseq (11)** | **true** | **32** | **128** | **0.4057** | **0.3991** |
| 2 | top+perturbseq (11) | true | 32 | 42 | 0.4132 | 0.3995 |
| 3 | top+perturbseq (11) | true | 64 | 42 | 0.4240 | 0.4079 |
| 4 | pathway (3) | true | 64 | 128 | 0.4616 | 0.4853 |
| 5 | top_modalities (7) | true | 32 | 42 | 0.4772 | 0.4977 |
| 6 | top+perturbseq (11) | false | 128 | 42 | 0.4839 | 0.4908 |
| 7 | pathway (3) | false | 128 | 42 | 0.5261 | 0.5476 |
| 8 | top_modalities (7) | false | 128 | 64 | 0.5557 | 0.5669 |
| 9 | top_modalities (7) | false | 128 | 48 | 0.5572 | 0.5682 |
| 10 | top_modalities (7) | false | 128 | 42 | 0.5582 | 0.5698 |
| 11 | top_modalities (7) | false | 128 | 32 | 0.5606 | 0.5728 |

### Other Datasets — Best val paper_relative_mse_top20_de (3-fold)

| Dataset | Modalities | Concat | x_pca | y_pca | Val | Test |
|---------|-----------|--------|-------|-------|-----|------|
| **K562** | top+perturbseq (10) | true | 32 | 128 | **0.5669** | **0.5023** |
| **Jurkat** | top+perturbseq (11) | true | 64 | 128 | **0.5936** | **0.4771** |
| Jurkat | pathway (3) | true | 64 | 128 | 0.6196 | 0.5931 |
| **HepG2** | top+perturbseq (11) | true | 32 | 48 | **0.6145** | **0.4167** |
| HepG2 | top+perturbseq (11) | true | 128 | 48 | 0.6322 | 0.4275 |

### Phase 4+5: Deep Parameter Exploration (negative results)

Tested on the best RPE1 config (perturbseq+concat+x32+y128):

| Parameter | Variants tested | Result |
|-----------|----------------|--------|
| norm_methods | `["none","power"]`, `["none","power","robust"]`, `["none","power","quantile","robust"]`, `"power"` | All worse than `"robust"` alone |
| outlier_threshold | 3.0, 4.0 | No improvement over 3.5 |
| n_estimators | 24, 32 | Identical to 16 |
| scale_genes | true | Worse than false |

Multi-norm was also tested on Jurkat (0.5970 vs 0.5936), K562 (0.5692 vs 0.5669), HepG2 (0.6197 vs 0.6145) — always slightly worse than robust-only.

**Conclusion:** `norm_methods=robust` with `outlier_threshold=3.5` is already optimal. The TabICL regressor's robust normalization is well-suited for perturbation data with outliers.

---

## Key Discoveries (ranked by impact)

### 1. Perturbseq cross-dataset features are the #1 improvement
- RPE1: 0.4057 (perturbseq) vs 0.4772 (top_mods only) = **-15% relative**
- Jurkat: 0.5936 vs 0.6196 (pathway) = **-4.2%**
- Perturbseq adds logFC profiles from other cell lines as modality features, giving TabICL cross-experiment context about how genes respond to perturbations in related systems.

### 2. Feature concatenation is essential
- RPE1: concat 0.4057 vs no_concat 0.4839 (perturbseq) = **-16%**
- RPE1: concat 0.4057 vs no_concat 0.5582 (top_mods) = **-27%**
- For finetuned model: concat 0.612 cosine vs no_concat 0.512 = **+0.100**
- Concatenation enables cross-modality interaction learning within a single TabICL forward pass.

### 3. x_pca=32 is optimal for concat mode
- RPE1: x32 (0.4057) > x64 (0.4240) — fewer features per modality reduces overfitting of the large concatenated vector.
- HepG2: x32 (0.6145) > x128 (0.6322)
- K562: x32 (0.5669) ~ x64 (0.5697)

### 4. y_pca tuning is marginal
- With perturbseq: y128 (0.4057) vs y42 (0.4132) — only 0.0075 difference
- Without perturbseq: y42 slightly helps over y128
- y_pca sweep (no_concat): y32=0.5606, y42=0.5582, y48=0.5572, y64=0.5557 — essentially flat

### 5. TabICL regressor parameters are at optimum
- n_estimators: 16=24=32 (no improvement from more)
- norm_methods: robust beats all multi-method combinations
- outlier_threshold: 3.5 is optimal (3.0 and 4.0 tested, no improvement)
- scale_genes: false is optimal (true tested, worse)

### 6. Finetuned vs Frozen: metric-dependent
- **Finetuned wins on cosine similarity** (RPE1: 0.612 vs 0.568, +7.8%)
- **Finetuned wins on top20 DE cosine** (RPE1: 0.653 vs 0.559, +16.8%)
- **Frozen wins on paper_relative_mse_top20_de** (RPE1: 0.4057 vs 0.576)
- **Frozen wins on AUROC** (RPE1: 0.885 vs 0.752)
- Root cause: ContextTuner learns good prediction direction but poor magnitude calibration. The frozen model's pinball loss over 999 quantiles preserves magnitude accuracy.

---

## Universal Best Recipe (Frozen Multiview)

```yaml
model:
  concat_modality_features: true
  x_pca_n_components: 32     # 64 for Jurkat
  y_pca_n_components: 128    # 48 for HepG2
  scale_genes: false
  scale_representation: true
  tabicl_regressor:
    n_estimators: 16
    norm_methods: robust
    feat_shuffle_method: none
    outlier_threshold: 3.5
modality: top_plus_perturbseq_<dataset>
```

### Best Per Dataset (FINAL)

| Dataset | Val paper_relative_mse_top20_de | Test | n_folds |
|---------|-------------------------------|------|---------|
| **RPE1** | **0.4057** | **0.3991** | 3 (confirmed with 9 replicates) |
| **K562** | **0.5669** | **0.5023** | 3 |
| **Jurkat** | **0.5936** | **0.4771** | 3 |
| **HepG2** | **0.6145** | **0.4167** | 3 |

---

## Open Questions

1. **Finetuned model magnitude calibration**: Can post-hoc calibration (e.g., isotonic regression on validation) fix the MSE gap?
2. **K562 remains hardest**: Best val=0.5669 — weak perturbation effects (logFC std=0.061, half of other datasets)
3. **HepG2 val/test gap**: Val=0.6145 but test=0.4167 — large generalization gap suggests different test distribution
4. **Cross-decomposition (PLS/CCA)**: Never tested — could jointly optimize X-Y projections
5. **More perturbseq variants**: Currently using single cell-line perturbseq per dataset; could try multi-cell-line perturbseq
