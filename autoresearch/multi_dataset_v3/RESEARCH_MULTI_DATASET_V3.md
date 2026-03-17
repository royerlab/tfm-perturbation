# Multi-Dataset Autoresearch v3: Re-Normalized Data

**55 experiments** on re-normalized data across 4 datasets, 2 modality sets.
Date: 2026-03-17. Data re-normalized to fix preprocessing inconsistencies.

## What Changed from v2

- **Data re-normalized** — user identified inconsistencies in the preprocessing pipeline
- **Code updated** — 325 lines added to tabicl_multiview.py (coexpression virtual modalities, external perturbseq pseudobulk features, ListConfig import)
- **Config updated** — new fields: coexpression, coexpression_n_components, external_perturbseq, external_perturbseq_n_components, external_perturbseq_cache_dir
- **Package reinstall required** — first batch of ~58 jobs failed silently because the installed package was stale (missing `coexpression` parameter). Fixed by running `pip install -e ".[dev]"`

## Final Results (55 experiments, all complete)

| Dataset | v3 Best | v3 Test | v3 Modality | v2 Best | v2→v3 Change |
|---------|---------|---------|-------------|---------|--------------|
| nadig_hepg2 | **0.7521** | 0.7328 | top_mod (ypca) | 0.7438 | +1.1% |
| nadig_jurkat | **0.7230** | 0.7138 | fine_tune (nmfica) | 0.7302 | **-1.0% better** |
| replogle_k562 | 0.9664 | 0.9520 | top_mod (baseline) | 0.9664 | same |
| replogle_rpe1 | **0.3530** | 0.4063 | top_mod (ypca) | 0.3518 | +0.3% |

**Conclusion: Re-normalization had minimal impact.** Results are within 1% of v2 across all datasets. Jurkat improved slightly; others essentially unchanged.

## Per-Dataset Detailed Results

### nadig_hepg2 (23 experiments)

| Rank | Val MSE | Val Cos | Test MSE | Type | Modality |
|------|---------|---------|----------|------|----------|
| 1 | **0.7521** | 0.3777 | 0.7328 | tm_ypca | top_mod |
| 2 | 0.7526 | 0.3749 | 0.7268 | fusion | fine_tune |
| 3 | 0.7537 | 0.3789 | 0.7171 | fusion | fine_tune |
| 4 | 0.7580 | 0.3715 | 0.7687 | crosssplit | fine_tune |
| 5 | 0.7583 | 0.3704 | 0.7350 | tm_fusion | top_mod |

- PCA baselines: fine_tune 0.8512, top_mod 0.8512
- NMF+ICA: fine_tune 0.7630, top_mod 0.7636
- Fusion: best 0.7526 (fine_tune), 0.7583 (top_mod)
- y_pca sweep: best 0.7521 (top_mod y=72 or 80)
- Cross-split: 0.7580 (fine_tune split_id=1 or 2)
- Improvement over baseline: **-11.6%**

### nadig_jurkat (8 experiments)

| Rank | Val MSE | Val Cos | Test MSE | Type | Modality |
|------|---------|---------|----------|------|----------|
| 1 | **0.7230** | 0.6101 | 0.7138 | nmfica | fine_tune |
| 2 | 0.7369 | 0.6075 | 0.7263 | fusion | fine_tune |
| 3 | 0.7369 | 0.6075 | 0.7263 | tm_fusion | top_mod |
| 4 | 0.7553 | 0.6057 | 0.7444 | tm_fusion | top_mod |
| 5 | 0.7599 | 0.5986 | 0.7481 | fusion | fine_tune |

- NMF+ICA (y=108, norm=robust) is the best approach for jurkat
- Fusion modes competitive but not better than plain NMF+ICA
- Both modality sets produce identical fusion results (0.7369)
- Improvement over baseline: **~23%** (baseline ~0.95 from v2)

### replogle_k562 (2 experiments)

| Rank | Val MSE | Val Cos | Test MSE | Type | Modality |
|------|---------|---------|----------|------|----------|
| 1 | **0.9664** | 0.3534 | 0.9520 | tm_baselines | top_mod |
| 2 | 0.9672 | 0.3373 | 0.9539 | baselines | fine_tune |

- Only baselines run (NMF+ICA, fusion confirmed to hurt in v1/v2)
- top_modalities marginally better (0.9664 vs 0.9672)
- K562 remains intractable — ~0.3% improvement over PCA

### replogle_rpe1 (22 experiments)

| Rank | Val MSE | Val Cos | Test MSE | Type | Modality |
|------|---------|---------|----------|------|----------|
| 1 | **0.3530** | 0.7237 | 0.4063 | tm_ypca | top_mod |
| 2 | 0.3586 | 0.7288 | 0.3876 | crosssplit | fine_tune |
| 3 | 0.3588 | 0.7168 | 0.4127 | tm_fusion | top_mod |
| 4 | 0.3591 | 0.7230 | 0.4045 | tm_ypca | top_mod |
| 5 | 0.3622 | 0.7208 | 0.4097 | ypca | fine_tune |

- top_modalities slightly better (0.3530 vs 0.3622 for fine_tuning)
- Cross-split confirms robustness (0.3586 on different split)
- Fusion competitive (0.3588 top_mod) but not better than ypca sweep
- 2 crashed runs (ridge_stacking instability, val_mse > 40)
- Improvement over baseline: **~42%** (baseline ~0.615)

## Experiment Types

| Project | Description | # Experiments |
|---------|-------------|---------------|
| tabicl_v3_baselines | PCA defaults, fine_tuning, 4 datasets | 4 |
| tabicl_v3_nmfica | NMF+ICA best configs, fine_tuning | 3 |
| tabicl_v3_fusion | Fusion sweep (global/ridge/var_mod), fine_tuning | 9 |
| tabicl_v3_ypca | y_pca sweep, fine_tuning | 10 |
| tabicl_v3_crosssplit | split_id=1,2 validation, fine_tuning | 4 |
| tabicl_v3_test | Local test run | 1 |
| tabicl_v3_topmod_baselines | PCA defaults, top_modalities | 3 |
| tabicl_v3_topmod_nmfica | NMF+ICA best configs, top_modalities | 2 |
| tabicl_v3_topmod_fusion | Fusion sweep, top_modalities | 9 |
| tabicl_v3_topmod_ypca | y_pca sweep, top_modalities | 10 |
| tabicl_v3_topmod_crosssplit | (failed initial batch — empty) | 0 |
| **Total** | | **55** |

Note: topmod_crosssplit experiments failed in the initial batch (stale package) and were not resubmitted since fine_tuning crosssplits already confirmed robustness.

## Key Findings Across v1/v2/v3

### Universal (confirmed across all campaigns)
1. **NMF on X + ICA on Y** improves 3/4 datasets (not K562)
2. **scale_representation=true** and **scale_genes=false** are critical
3. **Fusion modes** (global, ridge_stacking) provide 10-23% improvement — discovered in v2, confirmed in v3
4. **Lasso_stacking is unstable** — crashes consistently across all campaigns
5. **K562 is intractable** — PCA baseline is optimal, nothing helps
6. **top_modalities** (StringDB) slightly better than **fine_tuning** (GenePT) for hepg2 and rpe1

### Dataset-Specific Best Configs (v3, re-normalized data)

**nadig_hepg2** (val=0.7521):
```
modality=top_modalities
model.x_decomposition=nmf model.y_decomposition=ica
model.y_pca_n_components=<72-84> model.tabicl_regressor.norm_methods=none
model.scale_representation=true model.scale_genes=false
model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5
```

**nadig_jurkat** (val=0.7230):
```
modality=fine_tuning  (or top_modalities — similar results)
model.x_decomposition=nmf model.y_decomposition=ica
model.y_pca_n_components=108 model.tabicl_regressor.norm_methods=robust
model.scale_representation=true model.scale_genes=false
model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5
```

**replogle_rpe1** (val=0.3530):
```
modality=top_modalities
model.x_decomposition=nmf model.y_decomposition=ica
model.y_pca_n_components=<38-42> model.tabicl_regressor.norm_methods=robust
model.scale_representation=true model.scale_genes=false
model.tabicl_regressor.n_estimators=16 model.tabicl_regressor.outlier_threshold=3.5
```

**replogle_k562** (val=0.9664):
```
modality=top_modalities
# PCA defaults — no NMF/ICA/fusion helps
```

## Campaign History

| Campaign | Date | Data | # Experiments | Notes |
|----------|------|------|---------------|-------|
| v1 (multi_dataset) | 2026-03-15 | original | 100 | top_modalities only, no fusion modes |
| v2 (multi_dataset_v2) | 2026-03-16 | original | 105 | Both modality sets, fusion modes discovered |
| **v3 (multi_dataset_v3)** | **2026-03-17** | **re-normalized** | **55** | Confirmed v2 findings on clean data |

## Output Locations

- v3 TSV: `autoresearch/multi_dataset_v3/multi_dataset_v3_results.tsv` (55 rows)
- v2 TSV: `autoresearch/multi_dataset_v2/multi_dataset_v2_results.tsv` (105 rows)
- v1 TSV: `autoresearch/multi_dataset/multi_dataset_autoresearch_results.tsv` (100 rows)
- SLURM dirs: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/tabicl_v3_*/`
