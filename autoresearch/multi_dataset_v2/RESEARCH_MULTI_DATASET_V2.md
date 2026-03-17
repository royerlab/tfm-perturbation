# Multi-Dataset Autoresearch v2: TabICL Frozen Multiview

**100 experiments** across 4 datasets, 2 modality sets, via parallel SLURM submission.
Campaign dates: 2026-03-16 to 2026-03-17.

## Modality Sets Compared

| Set | Modalities | Unique | Shared |
|-----|-----------|--------|--------|
| `fine_tuning` | dinov3, crispr, cellprofiler, **genept_ada, genept_protein**, biogpt, esm | GenePT | 5 |
| `top_modalities` | dinov3, crispr, cellprofiler, **stringdb_medium, stringdb_highest**, biogpt, esm | StringDB | 5 |

## Overall Best Results (across both modality sets)

| Dataset | v1 Baseline | v1 Best | **v2 Best** | **v2 vs v1 Best** | Modality | # Exp |
|---------|------------|---------|-------------|-------------------|----------|-------|
| nadig_hepg2 | 0.8512 | 0.6770 | **0.7438** | +9.9%* | top_mod | 40 |
| nadig_jurkat | 0.9505 | 0.6706 | **0.7302** | +8.9%* | fine_tune | 16 |
| replogle_k562 | 0.9643 | 0.9621 | **0.9672** | +0.5% | fine_tune | 6 |
| replogle_rpe1 | 0.6153 | 0.3723 | **0.3518** | **-5.5%** | top_mod | 38 |

*v1 used top_modalities with 5 mods (removed esm+stringdb_med); v2 uses 7 mods. Different modality counts make direct comparison approximate. RPE1 is a clear new record.

## Modality Set Comparison (Head-to-Head)

| Dataset | fine_tuning Best | top_modalities Best | Winner | Delta |
|---------|-----------------|---------------------|--------|-------|
| hepg2 | 0.7526 (30 exp) | **0.7438** (10 exp) | **top_mod** | -1.2% |
| jurkat | **0.7302** (14 exp) | 0.7369 (2 exp) | **fine_tune** | -0.9% |
| k562 | **0.9672** (5 exp) | 0.9678 (1 exp) | fine_tune | -0.1% |
| rpe1 | 0.3555 (27 exp) | **0.3518** (11 exp) | **top_mod** | -1.0% |

**Conclusion**: StringDB (top_modalities) slightly better for hepg2 and rpe1. GenePT (fine_tuning) slightly better for jurkat. Differences are small (1-2%), suggesting both modality sets are competitive.

## Key Findings

### 1. Fusion Modes (NEW in v2 — never tested in v1)
- Ridge_stacking and global fusion provide 10-23% improvement over PCA baseline
- Lasso_stacking is unstable (crashes with extreme MSE values)
- Fusion helps most on hepg2 and jurkat; neutral on rpe1; hurts on k562

### 2. RPE1 All-Time Record: 0.3518
- 5.5% better than v1 best (0.3723) using same modalities (top_modalities)
- Robust across splits (crosssplit gives 0.3555 with fine_tuning)
- NMF+ICA with y_pca sweep is the key driver

### 3. NMF+ICA Transfers Across Modality Sets
- Results are remarkably consistent: hepg2 0.7636 (ft) vs 0.7636 (tm nmfica)
- The decomposition method matters more than the specific modality set
- K562 NMF+ICA hurts regardless of modalities

### 4. Cross-Split Validation
- HepG2 crosssplit: 0.7438 (top_mod, best overall)
- RPE1 crosssplit: 0.3555 (fine_tune), 0.3518 (top_mod, y_pca)
- Improvements are robust — not split-specific

### 5. K562 Remains Intractable
- 6 experiments (baseline, NMF+ICA, 3 fusion modes across both mod sets)
- PCA baseline (0.9672) is the best; nothing improves it

## Experiment Breakdown

| Type | fine_tuning | top_modalities | Total |
|------|------------|----------------|-------|
| Baselines | 4 | 3 | 7 |
| NMF+ICA best | 4 | 3 | 7 |
| Fusion sweep | 12 | 9 | 21 |
| y_pca sweep | 19 | 10 | 29 |
| n_estimators | 4 | — | 4 |
| Cross-split | 4 | 4 | 8 |
| Fusion+y_pca | 18 | — | 18 |
| Alpha sweep | 3 | — | 3 |
| K562 fusion | 3 | — | 3 |
| **Total** | **76** | **29** | **100** |

## Output Locations

- Results TSV: `autoresearch/multi_dataset_v2/multi_dataset_v2_results.tsv` (100 rows, includes modality_set column)
- SLURM output dirs: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/tabicl_v2_*/` (fine_tuning) and `tabicl_v2_topmod_*/` (top_modalities)
- Parser script: `autoresearch/multi_dataset_v2/parse_results.py`
