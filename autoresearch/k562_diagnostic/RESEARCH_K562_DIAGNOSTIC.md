# K562 NMF+ICA Failure Mode Diagnostic

## Overview

This document summarizes the diagnostic analysis comparing K562's perturbation response structure to HepG2, RPE1, and Jurkat. The goal is to understand why NMF+ICA decomposition helps the other three datasets but completely fails on K562.

## Phase 1: Spectral Characterization

### Effective Rank

| dataset   |   n_perturbations |   n_genes |   rank_50 |   rank_80 |   rank_90 |   rank_95 |   rank_99 |
|:----------|------------------:|----------:|----------:|----------:|----------:|----------:|----------:|
| K562      |              2057 |      8563 |        28 |       465 |       900 |      1270 |      1792 |
| HepG2     |              2346 |      6332 |        58 |       676 |      1125 |      1492 |      2029 |
| RPE1      |              2393 |      8749 |         2 |       177 |       612 |      1069 |      1852 |
| Jurkat    |              2353 |      6257 |       179 |       778 |      1203 |      1551 |      2058 |


**K562 rank_90 = 900** vs others mean = 980.0 (ratio = 0.92x)

### Spectral Decay & Kurtosis

| dataset   |   spectral_decay_rate |   condition_number |   median_kurtosis |   mean_kurtosis |   pct_supergaussian |
|:----------|----------------------:|-------------------:|------------------:|----------------:|--------------------:|
| K562      |           0.000842808 |            123.168 |           27.499  |         45.8628 |            100      |
| HepG2     |           0.000755798 |            189.965 |           16.5471 |         22.2283 |            100      |
| RPE1      |           0.000818931 |            455.305 |           26.5839 |         40.3172 |             99.2188 |
| Jurkat    |           0.000796119 |            129.41  |           28.2472 |         47.0836 |            100      |


### NMF Shift Pathology

| dataset   |   nmf_shift_l2 |   nmf_shift_cond |
|:----------|---------------:|-----------------:|
| K562      |        35.6973 |          2105.57 |
| HepG2     |        50.8831 |          1857.76 |
| RPE1      |        46.4446 |          2826.08 |
| Jurkat    |        50.3112 |          2349.45 |


![Eigenvalue Spectrum](phase1_eigenvalue_spectrum.png)

![Cumulative Variance](phase1_cumvar.png)

![Kurtosis Distribution](phase1_kurtosis_distribution.png)

## Phase 2: DE Gene Signal Capture

|   k |    HepG2 |    Jurkat |     K562 |     RPE1 |
|----:|---------:|----------:|---------:|---------:|
|   5 | 0.132515 | 0.0879079 | 0.200309 | 0.198292 |
|  10 | 0.156736 | 0.121098  | 0.248757 | 0.231484 |
|  20 | 0.183752 | 0.151558  | 0.299442 | 0.284321 |
|  50 | 0.220549 | 0.185825  | 0.365442 | 0.35293  |
| 100 | 0.253208 | 0.227115  | 0.419424 | 0.390499 |
| 128 | 0.270211 | 0.246334  | 0.442334 | 0.403194 |


At k=128: K562 signal capture = 0.4423, others mean = 0.3066

![Signal Capture](phase2_signal_capture.png)

![Effect Size](phase2_effect_size_distribution.png)

## Phase 3: ICA/NMF Decomposition Quality

### Reconstruction MSE

| dataset   |    pca_mse |    ica_mse |    nmf_mse | ica_converged   |   ica_n_iter |   n_components |
|:----------|-----------:|-----------:|-----------:|:----------------|-------------:|---------------:|
| K562      | 0.00135882 | 0.00135692 | 0.00141249 | True            |          132 |            128 |
| HepG2     | 0.00739085 | 0.00737398 | 0.0076549  | True            |          157 |            128 |
| RPE1      | 0.00275042 | 0.00274628 | 0.00289187 | True            |          113 |            128 |
| Jurkat    | 0.00605467 | 0.00603899 | 0.00623335 | True            |          108 |            128 |


K562 ICA/PCA MSE ratio = 0.9986 (1.0 means ICA adds nothing over PCA)

![Component Variance](phase3_component_r2.png)

## Phase 4: Cross-Dataset Summary

| dataset   |   n_perturbations |   n_genes |   mean_logfc |   std_logfc |   skewness_logfc |   kurtosis_logfc |   sparsity_pct |   mean_abs_gene_corr |
|:----------|------------------:|----------:|-------------:|------------:|-----------------:|-----------------:|---------------:|---------------------:|
| K562      |              2057 |      8563 |  0.00142211  |   0.0614497 |        0.344852  |         21.95    |       20.4338  |            0.0956495 |
| HepG2     |              2346 |      6332 | -0.00489891  |   0.129426  |       -0.185643  |          4.85631 |        8.42153 |            0.0905535 |
| RPE1      |              2393 |      8749 | -0.011711    |   0.110967  |       -0.538739  |         19.5869  |       14.6139  |            0.107081  |
| Jurkat    |              2353 |      6257 | -0.000719509 |   0.10518   |       -0.0748275 |          4.75188 |       10.2218  |            0.0634203 |


## Conclusions

### Hypothesis Evaluation

| # | Hypothesis | Supported? | Evidence |
|---|-----------|------------|----------|
| 1 | **Flat spectrum** — K562 has higher effective dimensionality | **NO** | K562 rank_90=900, *lower* than HepG2 (1125) and Jurkat (1203). RPE1 has the *lowest* rank_90 (612) yet benefits most from NMF+ICA (-40%). Spectral decay rates are nearly identical across datasets (~0.0008). |
| 2 | **Weak effects** — K562 perturbation effects have lower SNR | **YES (primary)** | K562 logFC std=0.061, roughly **half** of the other datasets (0.105–0.129). Median per-perturbation L2 effect size is 4.56 vs 7.2–8.9 for others. K562 sparsity is 20.4% (vs 8–15%). The signal is simply too small for decomposition rearrangement to help — there's not enough structure to redistribute. |
| 3 | **Gaussian components** — K562 PC scores are near-Gaussian, so ICA ≈ PCA | **NO** | All datasets have high excess kurtosis (median 16–28) and ~100% supergaussian components. ICA converges for all datasets. The ICA/PCA MSE ratio is ~0.999 for *all* datasets, not just K562 — ICA is essentially a rotation of PCA everywhere. |
| 4 | **NMF shift pathology** — Non-negativity shift distorts K562 more | **INVERTED** | K562 actually has the *smallest* NMF shift (L2=35.7 vs 46–51 for others), likely because its logFC values are smaller in magnitude. NMF convergence fails (hits max_iter=500) for *all* datasets equally. |

### Key Finding: K562's Perturbation Effects Are Too Weak

The dominant explanation is **weak perturbation effects** (Hypothesis 2):

- **K562 logFC std is 0.061** — roughly half of the next-smallest dataset (Jurkat at 0.105)
- **K562 element-wise kurtosis is 21.95** — indicating heavy tails with many near-zero values, consistent with most perturbations producing negligible expression changes
- **K562 sparsity is 20.4%** — double that of HepG2 (8.4%)
- Despite the weak effects, K562 actually has the **best signal capture** by PCA (44% at k=128 vs 25–40% for others), meaning PCA already extracts what signal exists efficiently

This means NMF+ICA on K562 is rearranging mostly noise. The decomposition can't improve on PCA because there's insufficient structured signal to exploit — not because the signal is too high-dimensional or because ICA fails technically.

### Implications for Pipeline

1. **NMF+ICA is not the right intervention for K562** — the bottleneck is signal magnitude, not decomposition basis
2. Potential avenues: stronger normalization, cell-count-weighted pseudobulk, or restricting to perturbations with detectable effects before decomposition
3. The finding that RPE1 benefits most from NMF+ICA despite having the *lowest* effective rank is consistent: RPE1's signal is concentrated in fewer dimensions but with decent magnitude, so basis rotation finds better structure
