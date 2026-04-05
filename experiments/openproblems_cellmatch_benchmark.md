# OpenProblems CellMatch Benchmark — Research Log

## Research Question

How well can different models predict drug-induced gene expression in unseen cell types, given only treated source cells and untreated target cells? Specifically:
1. How does **STACK** (a foundation model) compare to **TabICL-CellMatch** and **CatBoost-CellMatch** (fit-to-data baselines)?
2. Does the **number of PCA components** used for matching/prediction matter (TabICL PCA sweep: 10–200)?
3. Does restricting to **5,000 highly variable genes** (HVG) instead of the full transcriptome (21,265 genes) improve or degrade prediction quality?

---

## Dataset

**Source**: NeurIPS 2023 OpenProblems single-cell perturbation prediction challenge (`sc_counts.h5ad`).

| Property | Value |
|----------|-------|
| Total cells | 298,087 |
| Total genes | 21,265 |
| Donors | 3 (Donor_1, Donor_2, Donor_3) |
| Drugs | 144 (143 active + DMSO control) |
| Cell types | 4: T cells (source), NK cells, B cells, Myeloid cells (targets) |
| `.X` | log-normalized (normalize_total 1e4 + log1p) |
| `.raw.X` | raw integer counts |

### Per-donor breakdown

| Donor | Total cells | T cells (source) | NK cells | B cells | Myeloid cells |
|-------|-------------|-------------------|----------|---------|---------------|
| Donor_1 | 96,388 | 53,981 | — | — | — |
| Donor_2 | 103,026 | 67,695 | — | — | — |
| Donor_3 | 98,673 | 63,526 | — | — | — |

Target cell types appear in both treated (all 144 drugs) and control (DMSO) conditions. The STACK test sets contain only DMSO-treated target cells (4,161 / 3,869 / 3,558 cells per donor).

### Data variants

| Variant | Genes | HVG selection | Files |
|---------|-------|---------------|-------|
| **Full** | 21,265 | None | `Donor_{1,2,3}.h5ad`, `*_context.h5ad`, `*_test.h5ad` |
| **HVG** | 5,000 | seurat_v3 on raw counts (all donors combined) | `Donor_{1,2,3}_hvg.h5ad`, `*_hvg_context.h5ad`, `*_hvg_test.h5ad` |

All data stored in `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full/`.

Preparation scripts:
- `scripts/prepare_openproblems_benchmark.py` — full-gene per-donor files
- `scripts/prepare_openproblems_hvg.py` — HVG-filtered per-donor files (5k genes, seurat_v3 on raw counts)

---

## Task

**Cross-cell-type drug response prediction**: Given drug-treated T cells (source) and DMSO-treated target cells (NK/B/Myeloid), predict what the drug-treated target cells look like.

The pipeline per model per donor:
1. Learn a mapping from source (T cell) drug responses
2. Apply it to predict target cell type drug responses
3. Output per-drug h5ad files with predicted expression profiles

### Cell matching

TabICL-CellMatch and CatBoost-CellMatch use **optimal transport (OT)** to match source and target cells in PCA space. For each drug, treated source cells are matched to untreated target cells, and a regressor is trained on the matched pairs. The `ot_max_size=2000` parameter caps the number of cells used in the OT computation.

STACK uses its own internal matching mechanism based on its foundation model architecture.

---

## Models

### STACK (foundation model)

- **Type**: Pre-trained generative foundation model for single-cell data
- **Checkpoint**: `bc_large_aligned.ckpt` (basecount large, aligned)
- **Gene list**: `basecount_1000per_15000max.pkl` (model's fixed vocabulary)
- **Input**: Raw counts (context + test h5ad)
- **Output**: Raw counts (per-drug h5ad), log-normalized at eval time via `normalize_total(1e4) + log1p`
- **No training** — zero-shot inference only

### TabICL-CellMatch

- **Type**: In-context learning regressor applied per PCA component (or per gene)
- **Matching**: OT in PCA space → paired source-target cell sets per drug
- **Regressor**: TabICLv2 (`tabicl-regressor-v2-20260212.ckpt`), 8 estimators
- **Input**: Log-normalized expression
- **Output**: Log-normalized expression (inverse PCA transform)

**Variants tested:**

| Variant | n_pca (X matching) | y_pca | Gene set | Notes |
|---------|--------------------|-------|----------|-------|
| TabICL-pca10 | 10 | true (10) | Full (21k) | |
| TabICL-pca20 | 20 | true (20) | Full (21k) | |
| TabICL-pca50 | 50 | true (50) | Full (21k) | Default baseline |
| TabICL-pca100 | 100 | true (100) | Full (21k) | |
| TabICL-pca200 | 200 | true (200) | Full (21k) | |
| TabICL-gene | 50 | **false** | Full (21k) | Gene-level prediction, no PCA bottleneck on Y |
| TabICL-HVG-pca100 | 100 | true (100) | HVG (5k) | HVG experiment |

### CatBoost-CellMatch

- **Type**: Gradient-boosted trees (CatBoost) applied per PCA component
- **Matching**: Same OT matching as TabICL
- **Params**: 1000 iterations, depth 6, l2_leaf_reg 3.0, CPU
- **Input/Output**: Same as TabICL (log-normalized, PCA)

| Variant | n_pca | Gene set |
|---------|-------|----------|
| CatBoost-pca50 | 50 | Full (21k) |
| CatBoost-HVG-pca100 | 100 | HVG (5k) |

---

## Evaluation: cell-eval

All predictions are evaluated using the `cell-eval` `MetricsEvaluator` with `profile="full"`. Evaluation runs on CPU (16 threads, 256GB RAM) via SLURM.

### Metrics

| Metric | What it measures | Higher/Lower better |
|--------|-----------------|---------------------|
| `pearson_delta` | Pearson correlation of predicted vs real mean expression delta (treated - control) | Higher |
| `mse` / `mae` | Mean squared/absolute error of raw expression | Lower |
| `mse_delta` / `mae_delta` | MSE/MAE of expression delta | Lower |
| `de_spearman_sig` | Spearman correlation between predicted and real DE statistics (significant genes) | Higher |
| `de_direction_match` | Fraction of DE genes where predicted direction (up/down) matches real | Higher |
| `de_spearman_lfc_sig` | Spearman of log-fold-changes for significant genes | Higher |
| `de_sig_genes_recall` | Recall of truly significant DE genes in predicted significant set | Higher |
| `pr_auc` / `roc_auc` | Precision-recall / ROC AUC for identifying DE genes | Higher |
| `overlap_at_N` | Overlap of top-N DE genes between predicted and real | Higher |
| `precision_at_N` | Precision of top-N predicted DE genes | Higher |
| `discrimination_score_{l1,l2,cosine}` | Ability to distinguish perturbations from control | Higher |
| `pearson_edistance` | Energy distance between predicted and real distributions (Pearson-scaled) | Higher |
| `clustering_agreement` | Agreement of perturbation clusters between predicted and real | Higher |

### Aggregation

The agg results CSV contains descriptive statistics (count, mean, std, min, 25%, 50%, 75%, max) computed across all drugs for each model x donor x cell_type combination.

### Evaluation output

| Gene set | Output directory | Status |
|----------|-----------------|--------|
| Full (21k) | `openproblems/cell_eval/` | Complete |
| HVG (5k) | `openproblems_hvg/cell_eval/` | Running (2026-04-04) |

---

## Results: Full Genes (21,265 genes)

### Mean metrics across all donors and cell types

| Model | pearson_delta | de_spearman_sig | de_direction_match | de_sig_genes_recall | overlap@50 | overlap@100 | discrim_cosine | discrim_l2 | pearson_edist |
|-------|--------------|-----------------|-------------------|--------------------|-----------:|------------:|---------------:|-----------:|--------------:|
| **STACK** | 0.354 | 0.466 | **0.358** | 0.187 | **0.021** | **0.054** | 0.746 | 0.647 | **0.477** |
| TabICL-pca10 | 0.382 | 0.540 | 0.267 | **0.774** | 0.001 | 0.003 | 0.772 | 0.623 | 0.440 |
| TabICL-pca20 | 0.402 | 0.575 | 0.269 | 0.751 | 0.003 | 0.005 | 0.795 | 0.634 | 0.472 |
| **TabICL-pca50** | **0.412** | **0.575** | 0.266 | 0.734 | 0.007 | 0.009 | **0.794** | 0.632 | 0.444 |
| TabICL-pca100 | 0.403 | 0.559 | 0.261 | 0.729 | 0.005 | 0.009 | 0.789 | 0.623 | 0.440 |
| TabICL-pca200 | 0.379 | 0.537 | 0.255 | 0.720 | 0.003 | 0.006 | 0.772 | 0.617 | 0.422 |

### Key observations (full genes)

1. **TabICL-pca50 is the best overall** — highest pearson_delta (0.412) and de_spearman (0.575), though differences with pca20 and pca100 are small.
2. **STACK has the best direction matching** (0.358 vs ~0.26 for TabICL variants) — it correctly predicts up/down regulation more often, possibly because it operates in gene space rather than through a PCA bottleneck.
3. **PCA sweet spot is 20–100** — below 20 loses information, above 100 starts to overfit the matching. The pearson_delta curve peaks at pca50 and drops at pca200.
4. **CatBoost not evaluated with cell-eval on full genes** — only cellmatch_results.pkl internal metrics exist. HVG comparison below includes CatBoost.

### Per-cell-type patterns

- **B cells** consistently yield the highest pearson_delta (~0.45–0.52) across all models
- **NK cells** are the hardest (~0.27–0.35), likely because they are more transcriptionally distinct from the T cell source
- **Myeloid cells** are intermediate (~0.35–0.49)

---

## Results: HVG (5,000 genes)

### Mean metrics across all donors and cell types

| Model | pearson_delta | de_spearman_sig | de_direction_match | de_sig_genes_recall | overlap@50 | overlap@100 | discrim_cosine | discrim_l2 | pearson_edist |
|-------|--------------|-----------------|-------------------|--------------------|-----------:|------------:|---------------:|-----------:|--------------:|
| STACK-HVG | 0.441 | 0.487 | 0.417 | 0.238 | 0.069 | 0.107 | 0.716 | 0.670 | 0.524 |
| **TabICL-HVG-pca100** | **0.518** | **0.639** | 0.373 | 0.712 | 0.014 | 0.017 | **0.763** | 0.646 | 0.472 |
| CatBoost-HVG-pca100 | 0.504 | 0.602 | 0.365 | 0.731 | 0.014 | 0.017 | 0.727 | 0.605 | 0.412 |

### Key observations (HVG vs full genes)

1. **HVG filtering improves every model substantially.** TabICL pearson_delta jumps from 0.403 → 0.518 (+28%), STACK from 0.354 → 0.441 (+25%). Removing noise genes concentrates signal.
2. **TabICL-HVG-pca100 is the best model overall** — highest pearson_delta (0.518), de_spearman (0.639), and discrimination_cosine (0.763).
3. **CatBoost is competitive with TabICL on HVG** — within 3% on pearson_delta (0.504 vs 0.518) and de_spearman (0.602 vs 0.639). CatBoost is much faster to train.
4. **STACK dominates DEG overlap** — overlap@50 of 0.069 vs 0.014 for TabICL/CatBoost (~5x). Because STACK predicts in gene space, its top DE genes align better with ground truth. PCA-based models smear DE signal across components.
5. **STACK best on direction matching** (0.417) and pearson_edistance (0.524) — better distributional fidelity, consistent with full-gene results.
6. **TabICL/CatBoost best on DE recall** (~0.71–0.73) — PCA-based models call more genes as significant, improving recall at the cost of precision (low overlap scores).
7. **Discrimination scores roughly comparable** across all models (0.72–0.76 cosine), suggesting all models separate perturbations from control similarly well.

---

## File layout

```
openproblems/                              # Full-gene results (DO NOT MODIFY)
├── stack_Donor_{1,2,3}/                   # STACK predictions (raw counts)
├── tabicl_pca{10,20,50,100,200}_Donor_{1,2,3}/
│   └── predictions/*.h5ad
├── tabicl_gene_Donor_{1,2,3}/             # Gene-level TabICL (y_pca=false)
│   └── predictions/*.h5ad
├── catboost_pca50_Donor_{1,2,3}/
│   └── predictions/*.h5ad
└── cell_eval/                             # cell-eval on full genes
    ├── all_per_drug_results.csv
    └── all_agg_results.csv

openproblems_hvg/                          # HVG results (separate)
├── stack_hvg_Donor_{1,2,3}/
├── tabicl_hvg_pca100_Donor_{1,2,3}/
│   └── predictions/*.h5ad
├── catboost_hvg_pca100_Donor_{1,2,3}/
│   └── predictions/*.h5ad
└── cell_eval/                             # cell-eval on HVG
    ├── all_per_drug_results.csv
    └── all_agg_results.csv
```

---

## Scripts reference

| Script | Purpose |
|--------|---------|
| `scripts/prepare_openproblems_benchmark.py` | Generate full-gene per-donor h5ad files |
| `scripts/prepare_openproblems_hvg.py` | Generate HVG (5k) per-donor h5ad files |
| `scripts/run_stack_benchmark_slurm.sh` | STACK on full genes |
| `scripts/run_stack_benchmark_hvg_slurm.sh` | STACK on HVG |
| `scripts/run_tabicl_cellmatch_benchmark.sh` | TabICL pca50 on full genes |
| `scripts/run_tabicl_cellmatch_pca_sweep.sh` | TabICL PCA sweep (10–200) on full genes |
| `scripts/run_tabicl_cellmatch_gene_benchmark.sh` | TabICL gene-level on full genes |
| `scripts/run_tabicl_cellmatch_hvg_benchmark.sh` | TabICL pca100 on HVG |
| `scripts/run_catboost_cellmatch_benchmark.sh` | CatBoost pca50 on full genes |
| `scripts/run_catboost_cellmatch_hvg_benchmark.sh` | CatBoost pca100 on HVG |
| `scripts/submit_cell_eval.sh` | cell-eval on full-gene predictions |
| `scripts/submit_cell_eval_hvg.sh` | cell-eval on HVG predictions |
| `scripts/run_cell_eval.py` | cell-eval driver (full genes) |
| `scripts/run_cell_eval_hvg.py` | cell-eval driver (HVG) |

---

## Comparison notebook

`notebooks/cell_eval_comparison.ipynb` — loads both full-gene and HVG cell_eval CSVs, produces:
- Summary table of mean metrics per model
- Bar plots of key metrics by model (color-coded by gene set)
- Per-cell-type breakdown
- Per-drug violin distributions
- Per-donor consistency check

---

## Timeline

| Date | Event |
|------|-------|
| 2026-03-28 | OpenProblems data prepared, STACK + TabICL pca50 initial runs |
| 2026-03-29 | TabICL PCA sweep (10, 20, 50, 100, 200), CatBoost pca50 |
| 2026-03-30 | TabICL gene-level (y_pca=false) runs |
| 2026-04-03 | cell-eval evaluation on full-gene predictions (STACK + TabICL variants) |
| 2026-04-04 | HVG (5k) data preparation, STACK-HVG + TabICL-HVG-pca100 + CatBoost-HVG-pca100 runs |
| 2026-04-04 | cell-eval HVG evaluation completed, comparison notebook created |
| 2026-04-05 | Research log finalized with full results |
| 2026-04-05 | HVG sweep submitted: TabICL + CatBoost x {gene-level, pca50, pca100, pca200} |

---

## In-Progress: HVG Sweep (2026-04-05)

Full sweep of TabICL and CatBoost on HVG (5k genes) across 4 prediction modes.

### Job status

| Model | gene-level | pca50 | pca100 | pca200 |
|-------|:---:|:---:|:---:|:---:|
| TabICL HVG | RUNNING (29986447–49) | DONE | DONE | RUNNING (29986454) |
| CatBoost HVG | DONE | DONE | DONE | DONE |

Output dirs in `openproblems_hvg/`: `{tabicl,catboost}_hvg_{gene,pca50,pca100,pca200}_Donor_{1,2,3}/`

### Next steps when all jobs finish

1. **Update `run_cell_eval_hvg.py`** — add the new model variants to the `MODELS` dict:
   ```python
   "TabICL-HVG-gene": tabicl_hvg_gene_{d}/predictions
   "TabICL-HVG-pca50": tabicl_hvg_pca50_{d}/predictions
   "TabICL-HVG-pca200": tabicl_hvg_pca200_{d}/predictions
   "CatBoost-HVG-gene": catboost_hvg_gene_{d}/predictions
   "CatBoost-HVG-pca50": catboost_hvg_pca50_{d}/predictions
   "CatBoost-HVG-pca200": catboost_hvg_pca200_{d}/predictions
   ```
2. **Re-run cell-eval** via `submit_cell_eval_hvg.sh` (output to `openproblems_hvg/cell_eval_sweep/` to keep previous results)
3. **Update notebook** and research log with sweep results
4. **Key question**: does gene-level (no PCA bottleneck on Y) beat pca100 on HVG, mirroring the v7 ablation finding?
