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

TabICL-CellMatch, CatBoost-CellMatch, and NB-MLP-CellMatch match source and target **control** cells in PCA space. Two matching methods are supported:

- **OT**: Exact optimal transport via POT's `ot.emd` (network simplex). Squared Euclidean cost, normalised, uniform marginals. Updated 2026-04-06 from scipy's Hungarian algorithm (`linear_sum_assignment`).
- **NN**: Nearest-neighbour (1-NN) — for each target cell, find closest source cell.

The `ot_max_size=2000` parameter caps the number of source cells used in the OT cost matrix.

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
| TabICL-HVG-pca100 | 100 | true (100) | HVG (5k) | HVG experiment (OT matching) |
| TabICL-HVG-pca100-NN | 100 | true (100) | HVG (5k) | NN matching ablation |

### CatBoost-CellMatch

- **Type**: Gradient-boosted trees (CatBoost) applied per PCA component
- **Matching**: Same OT matching as TabICL
- **Params**: 1000 iterations, depth 6, l2_leaf_reg 3.0, CPU
- **Input/Output**: Same as TabICL (log-normalized, PCA)

| Variant | n_pca | Matching | Gene set |
|---------|-------|----------|----------|
| CatBoost-pca50 | 50 | OT | Full (21k) |
| CatBoost-HVG-pca100 | 100 | OT | HVG (5k) |
| CatBoost-HVG-pca100-NN | 100 | NN | HVG (5k) |

### NB-MLP CellMatch (new, 2026-04-06)

- **Type**: MLP trained with Negative Binomial log-likelihood
- **Matching**: Same OT/NN matching as TabICL
- **Architecture**: PCA → StandardScaler → MLP [256] → log(mu) per gene; learnable log(theta) per gene
- **Loss**: NB NLL on `expm1(log_normalized)` targets (continuous relaxation)
- **Training**: Adam (lr=1e-3, weight_decay=1e-5), 200 epochs, batch=256, grad clipping=1.0
- **Input**: Log-normalized expression
- **Output**: Log-normalized expression via `log1p(exp(log_mu))`

| Variant | n_pca | Hidden dims | Gene set |
|---------|-------|-------------|----------|
| NB-MLP-HVG-pca100 | 100 | [256] | HVG (5k) |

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

### Key observations (HVG vs full genes, original 3 models)

1. **HVG filtering improves every model substantially.** TabICL pearson_delta jumps from 0.403 → 0.518 (+28%), STACK from 0.354 → 0.441 (+25%). Removing noise genes concentrates signal.
2. **TabICL-HVG-pca100 is the best model overall** — highest pearson_delta (0.518), de_spearman (0.639), and discrimination_cosine (0.763).
3. **CatBoost is competitive with TabICL on HVG** — within 3% on pearson_delta (0.504 vs 0.518) and de_spearman (0.602 vs 0.639). CatBoost is much faster to train.
4. **STACK dominates DEG overlap** — overlap@50 of 0.069 vs 0.014 for TabICL/CatBoost (~5x). Because STACK predicts in gene space, its top DE genes align better with ground truth. PCA-based models smear DE signal across components.
5. **STACK best on direction matching** (0.417) and pearson_edistance (0.524) — better distributional fidelity, consistent with full-gene results.
6. **TabICL/CatBoost best on DE recall** (~0.71–0.73) — PCA-based models call more genes as significant, improving recall at the cost of precision (low overlap scores).
7. **Discrimination scores roughly comparable** across all models (0.72–0.76 cosine), suggesting all models separate perturbations from control similarly well.

### Updated HVG results: 6-model comparison (2026-04-06)

Cell-eval with full profile on all 6 HVG models (3 donors × 3 cell types each):

| Model | pearson_delta | de_spearman_sig | direction_match | DE_recall | overlap@50 | overlap@100 | discrim_cos | discrim_l2 | pearson_edist |
|-------|--------------|-----------------|-----------------|-----------|-----------|------------|------------|-----------|--------------|
| **TabICL OT** | **0.519** | **0.632** | 0.375 | 0.730 | 0.011 | 0.015 | **0.763** | 0.653 | 0.489 |
| CatBoost OT | 0.507 | 0.603 | 0.367 | 0.750 | 0.012 | 0.016 | 0.732 | 0.619 | 0.411 |
| NB-MLP OT | 0.460 | 0.038 | 0.356 | **0.894** | 0.011 | 0.014 | 0.741 | 0.661 | 0.504 |
| STACK | 0.441 | 0.487 | **0.417** | 0.238 | **0.069** | **0.107** | 0.716 | **0.670** | **0.524** |
| TabICL NN | 0.434 | 0.579 | 0.339 | 0.701 | 0.008 | 0.012 | 0.725 | 0.607 | 0.424 |
| CatBoost NN | 0.417 | 0.490 | 0.326 | 0.658 | 0.010 | 0.015 | 0.668 | 0.542 | 0.400 |

**Per-cell-type pearson_delta:**

| Model | NK cells | B cells | Myeloid |
|-------|---------|---------|---------|
| TabICL OT | 0.478 | 0.592 | 0.487 |
| CatBoost OT | 0.465 | 0.578 | 0.478 |
| NB-MLP OT | 0.405 | 0.528 | 0.447 |
| STACK | 0.414 | 0.493 | 0.415 |
| TabICL NN | 0.454 | 0.572 | 0.275 |
| CatBoost NN | 0.426 | 0.537 | 0.287 |

### Key observations (6-model comparison)

1. **OT vs NN confirmed by cell-eval.** TabICL OT beats NN by +0.085 pearson_delta, CatBoost by +0.090. The gap is largest on Myeloid cells (0.487 vs 0.275 for TabICL, 0.478 vs 0.287 for CatBoost).
2. **NB-MLP has a DE specificity problem.** `de_spearman_sig` is near zero (0.038) — the model produces good overall correlation (pearson_delta=0.460, above STACK) but DE gene ranking is essentially random. Very high DE recall (0.894) confirms it calls almost everything as DE (all genes shift similarly). The MLP is smoothing gene-specific differential effects.
3. **NB-MLP beats STACK on pearson_delta** (0.460 vs 0.441) and on Myeloid (0.447 vs 0.415), but lacks gene-level DE resolution.
4. **NB-MLP has strong distributional metrics** — pearson_edistance (0.504) and discrim_l2 (0.661) are second only to STACK (0.524, 0.670). The NB likelihood helps with distributional fidelity.
5. **STACK still dominates DEG overlap** (0.069 vs 0.011–0.012) and direction matching (0.417) — gene-space prediction preserves DE structure that PCA/MLP-based models lose.
6. **TabICL OT is the overall winner** — best on pearson_delta, de_spearman, and discrimination_cosine.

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
| 2026-04-06 | OT matching upgraded: scipy Hungarian → POT `ot.emd` (network simplex) |
| 2026-04-06 | Matching ablation: OT vs NN for TabICL + CatBoost on HVG — OT wins by large margin |
| 2026-04-06 | New model: NB-MLP CellMatch — MLP with NB loss, first HVG run complete (R²=0.193) |
| 2026-04-06 | Cell-eval completed for 6 models (STACK, TabICL OT/NN, CatBoost OT/NN, NB-MLP) |
| 2026-04-07 | Gene-level HVG approach dropped (wall-time exceeded). Research log finalized |
| 2026-04-08 | Context cell count sweep: subsampled data prep, 36 SLURM jobs (TabICL + CatBoost + STACK × 4 fracs × 3 donors), cell-eval submitted |
| 2026-04-09 | 2k HVG experiment (matching STACK paper protocol): data prep, 9 model jobs, cell-eval complete. Confirms gene selection explains metric gap vs paper |

---

## OT Matching Upgrade & Matching Ablation (2026-04-06)

### OT solver: scipy → POT

Replaced the OT matching implementation in `_match_ot()` across TabICL-CellMatch, CatBoost-CellMatch (inherited), and the new NB-MLP model:

| | Before | After |
|--|--------|-------|
| **Solver** | `scipy.optimize.linear_sum_assignment` (Hungarian) | `ot.emd` (POT, network simplex) |
| **Cost** | Euclidean distance (`cdist`) | Squared Euclidean (`ot.dist`), normalised |
| **Marginals** | None (pure assignment) | Uniform marginals (proper OT) |
| **Plan** | 1-to-1 (min-cost bipartite matching) | Sparse transport plan (~1-to-1 with uniform marginals) |

POT 0.9.6 was already installed. Typical cost matrix: 2000 × 600–1900. The change is a drop-in replacement — same method signature, same downstream data flow.

### Matching method ablation: OT vs NN

Ran all HVG-pca100 models with both OT and nearest-neighbour (1-NN) matching to quantify the impact of matching strategy.

**Internal metrics (mean R² / Pearson across 3 donors × 3 cell types):**

| Model | Matching | Mean R² | Mean Pearson |
|-------|----------|--------:|-------------:|
| **TabICL** | **OT (POT)** | **0.2718** | **0.5182** |
| CatBoost | OT (POT) | 0.2509 | 0.5069 |
| NB-MLP | OT (POT) | 0.1928 | 0.4599 |
| TabICL | NN | 0.2010 | 0.4326 |
| CatBoost | NN | 0.1153 | 0.4165 |

**Per-cell-type breakdown:**

| Model | Matching | NK cells R² | B cells R² | Myeloid R² |
|-------|----------|------------:|-----------:|-----------:|
| TabICL | OT | 0.2356 | 0.3498 | 0.2300 |
| TabICL | NN | 0.2075 | 0.3203 | 0.0752 |
| CatBoost | OT | 0.2152 | 0.3178 | 0.2197 |
| CatBoost | NN | 0.1020 | 0.1988 | 0.0449 |
| NB-MLP | OT | 0.1551 | 0.2582 | 0.1651 |

**Key observations:**

1. **OT consistently and substantially beats NN** — +35% R² for TabICL, +117% for CatBoost.
2. **Myeloid is where OT helps most** — NN matching collapses on Myeloid cells (R²=0.08 for TabICL, 0.04 for CatBoost) while OT maintains reasonable performance (~0.22).
3. **B cells are easiest** for all models and matching methods — closest to T cell source transcriptionally.
4. **CatBoost is more sensitive to matching quality** than TabICL (NN degrades CatBoost more).

---

## New Model: NB-MLP CellMatch (2026-04-06)

### Motivation

Replace the per-component TabICL regressor + inverse PCA approach with an MLP trained under Negative Binomial likelihood. This:
- Models gene expression counts directly (proper generative model with overdispersion)
- Maps source PCA embeddings → NB rate per gene in a single forward pass
- Learns one dispersion parameter per gene jointly with the MLP

### Architecture

```
Source PCA (n_pca) → StandardScaler → MLP → log(mu) per gene
                                        ↓
                              exp(log_mu) = NB rate
                                        ↓
                              NB NLL loss vs expm1(target)
                                        ↓
                    Prediction: log1p(mu) → log-normalized space
```

- **MLP**: `n_pca → [256] → n_genes` (ReLU, dropout=0.1)
- **Dispersion**: learnable `log(theta)` per gene, init at `log(10)`
- **Bias init**: last-layer bias set to `log(mean_counts)` for stable convergence
- **Training**: Adam (lr=1e-3), grad clipping (1.0), 200 epochs, batch=256
- **Loss**: continuous NB NLL on `expm1(log_normalized)` targets

### Implementation

- **Module**: `src/ops_multi_modal/models/transcriptomics/nb_cellmatch.py`
- **Config**: `experiments/configs/model/transcriptomics/nb_cellmatch_base.yaml`
- **Tests**: `tests/test_nb_cellmatch.py` (11 tests, all passing) — covers NB NLL math, MLP shapes, training convergence, end-to-end fit with synthetic h5ad

### Initial results (HVG, OT matching, default hyperparams)

NB-MLP sits between TabICL-OT and TabICL-NN on internal metrics (R²=0.193, Pearson=0.460). This is a first pass with default architecture — room for improvement via:
- Deeper MLP / wider hidden layers
- Learning rate scheduling
- Validation-based early stopping
- Tuning n_epochs and dropout

---

## Cell-Eval: Expanded HVG Comparison (2026-04-06)

### Status: Complete

Cell-eval job **30034911** completed for all 6 model variants:
- STACK-HVG
- TabICL-HVG-pca100 (OT, POT solver)
- TabICL-HVG-pca100-NN
- CatBoost-HVG-pca100 (OT, POT solver)
- CatBoost-HVG-pca100-NN
- NB-MLP-HVG-pca100 (OT)

Output: `openproblems_hvg/cell_eval/` — see "Updated HVG results" section above for full tables.

---

## Updated File Layout

```
openproblems_hvg/
├── stack_hvg_Donor_{1,2,3}/
├── tabicl_hvg_pca100_Donor_{1,2,3}/predictions/      # OT (POT)
├── tabicl_hvg_pca100_nn_Donor_{1,2,3}/predictions/   # NN
├── catboost_hvg_pca100_Donor_{1,2,3}/predictions/     # OT (POT)
├── catboost_hvg_pca100_nn_Donor_{1,2,3}/predictions/  # NN
├── nb_hvg_pca100_Donor_{1,2,3}/predictions/           # NB-MLP, OT
└── cell_eval/                                          # cell-eval results
```

## New Scripts

| Script | Purpose |
|--------|---------|
| `scripts/run_tabicl_cellmatch_hvg_nn_benchmark.sh` | TabICL pca100 with NN matching on HVG |
| `scripts/run_catboost_cellmatch_hvg_nn_benchmark.sh` | CatBoost pca100 with NN matching on HVG |
| `scripts/run_nb_cellmatch_hvg_benchmark.sh` | NB-MLP pca100 on HVG |

---

## HVG Sweep (2026-04-05) — Closed

Full sweep of TabICL and CatBoost on HVG (5k genes) across 4 prediction modes.

### Job status

| Model | gene-level | pca50 | pca100 | pca200 |
|-------|:---:|:---:|:---:|:---:|
| TabICL HVG | DROPPED (wall-time) | DONE | DONE | DONE |
| CatBoost HVG | DONE | DONE | DONE | DONE |

**Gene-level prediction (`y_pca=false`) dropped.** TabICL gene-level HVG jobs (29986447–49) exceeded the 24h wall-time limit — predicting one TabICL regressor per gene (~5000) is ~50x slower than per-PCA-component (~100). The approach is impractical for HVG and not pursued further.

---

## Current Status (2026-04-08)

### Completed experiments

All baseline results are final and available in `openproblems_hvg/cell_eval/`. Context cell count sweep predictions complete; cell-eval running.

| Model | Matching | pearson_delta | de_spearman | Status |
|-------|----------|--------------|-------------|--------|
| TabICL-HVG-pca100 | OT (POT) | **0.519** | **0.632** | Best overall |
| CatBoost-HVG-pca100 | OT (POT) | 0.507 | 0.603 | Competitive, faster |
| NB-MLP-HVG-pca100 | OT | 0.460 | 0.038 | Good correlation, no DE specificity |
| STACK-HVG | — | 0.441 | 0.487 | Best DEG overlap + direction |
| TabICL-HVG-pca100 | NN | 0.434 | 0.579 | OT clearly better |
| CatBoost-HVG-pca100 | NN | 0.417 | 0.490 | OT clearly better |

### Open questions / next steps

1. **NB-MLP DE specificity**: The model achieves good pearson_delta (above STACK) but near-zero de_spearman — the single hidden layer smooths gene-specific effects. Possible fixes: deeper/wider MLP, gene-group heads, or a hybrid approach combining PCA-component prediction with NB loss.
2. **NB-MLP hyperparameter tuning**: Current results are with defaults (1×256, 200 epochs, lr=1e-3). Systematic sweep not yet done.
3. **Full-gene cell-eval**: Only run for STACK + TabICL PCA sweep. Could extend to CatBoost and NB-MLP on full genes if needed.

---

## Context Cell Count Sweep (2026-04-08)

### Motivation

Measure how model performance degrades as fewer source cells are available "in context". All subsampling is done at the data level — no model code changes. Existing full-data runs serve as the 1.0 baseline.

### Sweep fractions

`[0.1, 0.25, 0.5, 0.75]` (+ existing runs as 1.0 baseline)

### Data subsampling

**Script**: `scripts/prepare_openproblems_hvg_subsample.py` (seed=42)

For each donor × fraction:
- **TabICL/CatBoost**: Load `{Donor}_hvg.h5ad`, subsample source control cells (T cells + DMSO) to `fraction × n_source_ctrl`, keep all other cells (drug-treated source, all target cells) intact. Output: `{Donor}_hvg_sub{frac}.h5ad`.
- **STACK**: Load `{Donor}_hvg_context.h5ad`, subsample all cells to `fraction × n_total`. Output: `{Donor}_hvg_context_sub{frac}.h5ad`. Test files (`{Donor}_hvg_test.h5ad`) unchanged.

All files written to same directory as originals.

### Source control cell counts

| Donor | Full (1.0) | 0.75 | 0.5 | 0.25 | 0.1 |
|-------|-----------|------|-----|------|-----|
| Donor_1 | 4,696 | 3,522 | 2,348 | 1,174 | 469 |
| Donor_2 | 6,631 | 4,973 | 3,315 | 1,657 | 663 |
| Donor_3 | 5,537 | 4,152 | 2,768 | 1,384 | 553 |

### STACK context cell counts

| Donor | Full (1.0) | 0.75 | 0.5 | 0.25 | 0.1 |
|-------|-----------|------|-----|------|-----|
| Donor_1 | 53,981 | 40,485 | 26,990 | 13,495 | 5,398 |
| Donor_2 | 67,695 | 50,771 | 33,847 | 16,923 | 6,769 |
| Donor_3 | 63,526 | 47,644 | 31,763 | 15,881 | 6,352 |

### Jobs submitted

| Sweep | Models | Jobs | SLURM IDs | Status |
|-------|--------|------|-----------|--------|
| TabICL + CatBoost | 2 × 3 donors × 4 fracs | 24 | 30160225–30160251 | Complete |
| STACK | 3 donors × 4 fracs | 12 | 30160253–30160265 | Complete |
| **Cell-eval** | 3 models × 4 fracs × 3 donors × 3 CTs | 1 | 30255856 | **Complete** |

### Evaluation

**Script**: `scripts/run_cell_eval_hvg_subsample.py`
**Submitter**: `scripts/submit_cell_eval_subsample.sh`
**Output**: `openproblems_hvg/cell_eval_subsample/`

Ground truth is always the full (unsubsampled) donor files. Results include a `fraction` column for analysis.

### Results — Mean metrics across donors and cell types

| Model | Fraction | pearson_delta | de_spearman | de_spearman_lfc | direction_match | DE_recall | overlap@50 | pr_auc | discrim_cos | discrim_l1 | edist | mae |
|-------|----------|--------------|-------------|-----------------|-----------------|-----------|-----------|--------|------------|-----------|-------|-----|
| TabICL OT | 0.10 | 0.508 | 0.612 | 0.386 | 0.374 | 0.633 | 0.017 | 0.068 | 0.753 | 0.624 | 0.472 | 0.036 |
| TabICL OT | 0.25 | 0.516 | 0.627 | 0.297 | 0.374 | 0.682 | 0.015 | 0.066 | 0.761 | 0.624 | 0.470 | 0.036 |
| TabICL OT | 0.50 | 0.519 | 0.633 | 0.296 | 0.375 | 0.707 | 0.013 | 0.065 | 0.763 | 0.623 | 0.476 | 0.036 |
| TabICL OT | 0.75 | 0.523 | 0.632 | 0.298 | 0.376 | 0.720 | 0.011 | 0.065 | 0.767 | 0.623 | 0.481 | 0.036 |
| TabICL OT | **1.00** | **0.519** | **0.632** | **0.301** | **0.375** | **0.730** | **0.011** | **0.064** | **0.763** | **0.624** | **0.489** | **0.036** |
| CatBoost OT | 0.10 | 0.489 | 0.565 | 0.076 | 0.360 | 0.576 | 0.010 | 0.075 | 0.698 | 0.578 | 0.385 | 0.037 |
| CatBoost OT | 0.25 | 0.502 | 0.590 | 0.025 | 0.364 | 0.676 | 0.010 | 0.070 | 0.722 | 0.590 | 0.409 | 0.036 |
| CatBoost OT | 0.50 | 0.506 | 0.602 | 0.070 | 0.365 | 0.716 | 0.013 | 0.065 | 0.731 | 0.594 | 0.403 | 0.036 |
| CatBoost OT | 0.75 | 0.509 | 0.599 | 0.122 | 0.368 | 0.738 | 0.013 | 0.063 | 0.736 | 0.595 | 0.410 | 0.036 |
| CatBoost OT | **1.00** | **0.507** | **0.603** | **0.154** | **0.367** | **0.750** | **0.012** | **0.062** | **0.732** | **0.594** | **0.410** | **0.036** |
| STACK | 0.10 | 0.400 | 0.380 | 0.489 | 0.429 | 0.268 | 0.054 | 0.162 | 0.711 | 0.620 | 0.475 | 0.075 |
| STACK | 0.25 | 0.425 | 0.479 | 0.475 | 0.419 | 0.247 | 0.068 | 0.169 | 0.715 | 0.623 | 0.479 | 0.074 |
| STACK | 0.50 | 0.435 | 0.480 | 0.483 | 0.418 | 0.240 | 0.071 | 0.169 | 0.718 | 0.624 | 0.488 | 0.074 |
| STACK | 0.75 | 0.439 | 0.482 | 0.479 | 0.419 | 0.241 | 0.068 | 0.167 | 0.713 | 0.624 | 0.522 | 0.074 |
| STACK | **1.00** | **0.441** | **0.488** | **0.479** | **0.418** | **0.238** | **0.069** | **0.168** | **0.716** | **0.625** | **0.524** | **0.074** |

### Key observations

1. **All models are remarkably robust to context reduction.** TabICL loses only 2% pearson_delta going from 100% → 10% of source control cells (0.519 → 0.508). CatBoost drops 3.6% (0.507 → 0.489). Even at 10% context, both outperform STACK at 100%.

2. **STACK is most sensitive to context size.** pearson_delta drops 9.3% (0.441 → 0.400) at 10%, and de_spearman drops 22% (0.487 → 0.380). This makes sense: STACK operates on raw cell populations, so fewer cells directly degrade its generative conditioning.

3. **DE recall degrades more than correlation.** TabICL DE_recall drops from 0.730 → 0.634 (−13%) at 10% while pearson_delta barely moves. CatBoost shows a similar pattern (0.750 → 0.576, −23%). Fewer context cells reduce statistical power for detecting DE genes.

4. **TabICL saturates early.** Performance at 25% context is within 1% of full data on pearson_delta (0.516 vs 0.519) and de_spearman (0.627 vs 0.632). Diminishing returns beyond ~25% of source cells.

5. **CatBoost needs more context than TabICL.** CatBoost continues to improve from 25% to 75% on most metrics, while TabICL plateaus earlier. The gradient-boosted trees benefit more from additional training examples.

6. **STACK's DEG overlap is stable.** overlap@50 stays ~0.054–0.071 across all fractions — the foundation model's gene-level predictions maintain structural DE patterns even with reduced context.

### File layout (subsampled)

```
openproblems_hvg/
├── tabicl_hvg_pca100_sub{0.1,0.25,0.5,0.75}_Donor_{1,2,3}/predictions/
├── catboost_hvg_pca100_sub{0.1,0.25,0.5,0.75}_Donor_{1,2,3}/predictions/
├── stack_hvg_sub{0.1,0.25,0.5,0.75}_Donor_{1,2,3}/
└── cell_eval_subsample/
```

### New scripts

| Script | Purpose |
|--------|---------|
| `scripts/prepare_openproblems_hvg_subsample.py` | Create subsampled h5ad files |
| `scripts/run_cellmatch_context_sweep.sh` | SLURM sweep for TabICL + CatBoost |
| `scripts/run_stack_context_sweep.sh` | SLURM sweep for STACK |
| `scripts/run_cell_eval_hvg_subsample.py` | cell-eval driver for sweep predictions |
| `scripts/submit_cell_eval_subsample.sh` | SLURM submitter for cell-eval |

---

## 2k HVG Evaluation — Matching STACK Paper Protocol (2026-04-09)

### Motivation

The STACK paper states: *"All metrics were computed on top 2000 log-normalized highly variable genes, identified from the concatenation of target and query data."* Our standard pipeline uses 5000 HVGs. This experiment tests whether the gene count difference explains metric discrepancies vs the paper.

### Data preparation

**Script**: `scripts/prepare_openproblems_hvg2k.py` — same as `prepare_openproblems_hvg.py` but with `n_top_genes=2000` and `_hvg2k` suffix.

### Results — 2k vs 5k HVG (mean across donors and cell types)

| Model | Gene set | pearson_delta | de_spearman | de_spearman_lfc | direction_match | DE_recall | overlap@50 | pr_auc | discrim_cos | discrim_l1 | edist | mae |
|-------|----------|--------------|-------------|-----------------|-----------------|-----------|-----------|--------|------------|-----------|-------|-----|
| TabICL OT | 5k | 0.519 | 0.632 | 0.301 | 0.375 | 0.730 | 0.011 | 0.064 | 0.763 | 0.624 | 0.489 | 0.036 |
| TabICL OT | **2k** | **0.564** | **0.667** | **0.417** | **0.463** | **0.749** | **0.023** | **0.110** | 0.763 | **0.637** | **0.543** | 0.050 |
| CatBoost OT | 5k | 0.507 | 0.603 | 0.154 | 0.367 | 0.750 | 0.012 | 0.062 | 0.732 | 0.594 | 0.410 | 0.036 |
| CatBoost OT | **2k** | **0.553** | **0.642** | **0.280** | **0.456** | **0.764** | **0.025** | **0.106** | 0.731 | **0.603** | **0.481** | 0.051 |
| STACK | 5k | 0.441 | 0.488 | 0.479 | 0.418 | 0.238 | 0.069 | 0.168 | 0.716 | 0.625 | 0.524 | 0.074 |
| STACK | **2k** | **0.476** | **0.525** | **0.490** | **0.484** | **0.300** | **0.116** | **0.230** | 0.706 | **0.640** | **0.567** | 0.102 |

### Key observations

1. **2k HVG boosts all models substantially.** Restricting to 2000 genes concentrates signal on the most variable genes, inflating correlation and DE metrics across the board.

2. **Largest gains on DE-specific metrics.** `de_spearman_lfc` improves +39% for TabICL (0.301 → 0.417) and +82% for CatBoost (0.154 → 0.280). `direction_match` gains +23–24% for TabICL/CatBoost. `pr_auc` roughly doubles for TabICL/CatBoost (+72%) and gains +37% for STACK.

3. **STACK's pr_auc now closer to paper values.** 0.230 on 2k HVG vs 0.168 on 5k, consistent with the paper's reported range. The 2k gene selection explains a large portion of the apparent gap.

4. **MAE increases on 2k.** Expected: HVGs have higher variance, so absolute errors on these genes are larger. This is not a degradation — the gene set is different.

5. **discrim_cosine unchanged.** Perturbation discrimination is gene-count-insensitive — it measures relative separation, not absolute expression accuracy.

6. **Ranking of models preserved.** TabICL > CatBoost > STACK on `pearson_delta` and `de_spearman` regardless of HVG count. STACK dominates `overlap@50`, `pr_auc`, `direction_match`, and `edist` in both settings.

### Notebook

`notebooks/cell_eval_hvg2k_comparison.ipynb` — grouped bar plots, percentage change, per-cell-type and per-donor breakdowns, per-drug violin distributions.

### New scripts

| Script | Purpose |
|--------|---------|
| `scripts/prepare_openproblems_hvg2k.py` | Create 2k-HVG per-donor h5ad files |
| `scripts/run_cellmatch_hvg2k_benchmark.sh` | SLURM: TabICL + CatBoost on 2k HVG |
| `scripts/run_stack_hvg2k_benchmark.sh` | SLURM: STACK on 2k HVG |
| `scripts/run_cell_eval_hvg2k.py` | cell-eval driver for 2k HVG |
| `scripts/submit_cell_eval_hvg2k.sh` | SLURM submitter for 2k HVG cell-eval |

---

## 2k HVG Full Rerun — OT + NN + TabPFN + STACK (2026-04-14)

### Motivation

Rerun ALL models on 2k HVG with both OT and NN matching, plus add TabPFN (which was missing from the original 2k HVG evaluation). This gives a complete 7-way comparison on the STACK paper's gene selection protocol.

### Scripts

All scripts consolidated into `scripts/openproblems_hvg2k/` (one per model×matching combo):

| Script | Model | Matching | Config | Output Dir Pattern |
|--------|-------|----------|--------|-------------------|
| `run_tabicl_ot.sh` | TabICL | OT | `transcriptomics/tabicl_cellmatch_base` | `tabicl_hvg2k_pca100_{donor}` |
| `run_tabicl_nn.sh` | TabICL | NN | `transcriptomics/tabicl_cellmatch_base` | `tabicl_hvg2k_pca100_nn_{donor}` |
| `run_catboost_ot.sh` | CatBoost | OT | `transcriptomics/catboost_cellmatch_base` | `catboost_hvg2k_pca100_{donor}` |
| `run_catboost_nn.sh` | CatBoost | NN | `transcriptomics/catboost_cellmatch_base` | `catboost_hvg2k_pca100_nn_{donor}` |
| `run_tabpfn_ot.sh` | TabPFN | OT | `transcriptomics/tabpfn_cellmatch_base` | `tabpfn_hvg2k_pca100_{donor}` |
| `run_tabpfn_nn.sh` | TabPFN | NN | `transcriptomics/tabpfn_cellmatch_base` | `tabpfn_hvg2k_pca100_nn_{donor}` |
| `run_stack.sh` | STACK | N/A | `stack-generation` binary | `stack_hvg2k_{donor}` |
| `run_all.sh` | — | — | Calls all 7 above | 21 total SLURM jobs |

All output goes to: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems_hvg2k/`

### SLURM parameters

- Partition: `gpu`, GPUs: 1, CPUs: 8, Memory: 128G
- Time: 24h (cell-match models), 6h (STACK)
- All scripts set `SCIPY_ARRAY_API=1` inside the `--wrap` (required due to transitive `tabpfn` import — see LEARNINGS.md)

### TabICL regressor overrides (v4 optimized settings, TabICL scripts only)

```
model.tabicl_regressor.n_estimators=16
model.tabicl_regressor.norm_methods=robust
model.tabicl_regressor.feat_shuffle_method=none
model.tabicl_regressor.outlier_threshold=3.5
```

### Data

Glob: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full/*_hvg2k.h5ad`
3 donors: Donor_1, Donor_2, Donor_3 (excluding `*_context.h5ad` and `*_test.h5ad`)

### Job status (as of 2026-04-14 ~15:30)

| Model | SLURM IDs | Status | Runtime |
|-------|-----------|--------|---------|
| STACK (3 jobs) | 30977221–30977223 | **Completed** | ~50–63 min |
| TabICL OT (3 jobs) | 30978699–30978701 | **Completed** | ~16–40 min |
| TabICL NN (3 jobs) | 30978702–30978704 | **Completed** | ~31–36 min |
| CatBoost OT (3 jobs) | 30978705–30978707 | **Completed** | ~13 min |
| CatBoost NN (3 jobs) | 30978708–30978710 | **Completed** | ~6 min |
| TabPFN OT (3 jobs) | 30977215, **30996115** (resubmit), 30977217 | **Running** (~5.5h) |
| TabPFN NN (3 jobs) | 30977218–30977220 | **Running** (~5.5h) |

**Note:** TabPFN OT Donor_2 (original job 30977216) segfaulted at ~5h22m (likely OOM). Resubmitted as job 30996115.

**Note:** The first submission of TabICL + CatBoost jobs (30977203–30977214) all failed instantly because `SCIPY_ARRAY_API=1` was not set in the `--wrap`. Fixed by adding `export SCIPY_ARRAY_API=1` inside all wrap commands and resubmitting.

### Code fix applied

Added `os.environ.setdefault("SCIPY_ARRAY_API", "1")` at the top of `src/ops_multi_modal/models/transcriptomics/__init__.py` so future scripts no longer need to export the env var manually.

### Next steps

1. Wait for TabPFN OT/NN jobs to complete
2. Run cell-eval on all 21 result directories (use `scripts/run_cell_eval_hvg2k.py` / `scripts/submit_cell_eval_hvg2k.sh` — will need updating to include TabPFN and NN variants)
3. Update results tables above with full 7-model comparison on 2k HVG
