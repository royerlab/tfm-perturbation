# Interp Q4 — Per-PC Difficulty Decomposition — Research Log

**Campaign start**: 2026-04-19
**W&B project** (proposed): `tfm_per_pc_ablation`
**Results directory**: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/tfm_per_pc_ablation/`
**Linked doc**: [`interp_experiments.md`](interp_experiments.md) — tackles **Q4** (per-PC difficulty decomposition)

---

## 1. Objective

Test whether the **TFM advantage is concentrated on lower-variance but biologically informative PCs**, rather than being uniform across all PCs.

The manuscript currently claims that perturbation effects are approximately linear in PCA space, but has not directly measured per-PC predictability across models. Q4 measures **per-PC `R²`** for a ladder of regressors spanning:

1. **Trivial** (`mean`) — predicts the train-mean for each PC, bounds the "signal vs noise" split.
2. **Linear** (`ridge`) — the strongest purely-linear predictor given concat PCA features.
3. **Non-linear tree** (`catboost`) — captures axis-aligned non-linearities.
4. **TFMs** (`TabPFN`, `TabICL`) — the method whose advantage we're decomposing.

### Why this is the right instrument for the hypothesis

Per-PC `R²` isolates *where* the model-gap opens:
- `Δ(ridge − mean)` = "how much linear signal is in this PC"
- `Δ(catboost − ridge)` = "how much additional axis-aligned non-linear signal"
- `Δ(TFM − catboost)` = "TFM-specific contribution beyond trees"

Plotting these deltas **as a function of PC index** gives a richer mechanism than the aggregate cosine_top20_de that the manuscript currently reports.

---

## 2. Scope

### Datasets (3) — same as Q1/Q2/Q3
- `nadig_hepg2`
- `nadig_jurkat`
- `replogle_rpe1_essential_unfiltered`

### Folds (5)
`data.split_id = 0,1,2,3,4`.

### Models (5)
| ID | Model | Per-PC fit time | Implementation |
|----|-------|-----------------|----------------|
| M0 | `mean` | <1 ms | `np.mean(y_train_pca[:, k])` |
| M1 | `ridge` | <100 ms | `sklearn.linear_model.Ridge(α=1.0)` |
| M2 | `catboost` | ~3–10 s | `catboost.CatBoostRegressor` (same params as `catboost_multiview` baseline) |
| M3 | `TabPFN` | ~5–15 s | `TabPFNRegressor(n_est=4)` |
| M4 | `TabICL` | ~3–5 s | `TabICLRegressor` with same kwargs as `tabicl_multiview_*_perturbseq.yaml` |

### Target PCs
Top **K = 128** y-PCs (matches baseline `y_pca_n_components=128`).

### Job layout
One job per **(dataset, fold, model_group)** — 3 model groups: `baselines` (M0+M1+M2), `tabpfn` (M3), `tabicl` (M4). Splitting TFMs into their own jobs lets the slow ones parallelize rather than serialising behind CatBoost.

3 datasets × 5 folds × 3 model groups = **45 jobs**. Under the 180-job budget.

## 3. Per-PC metrics

Logged per (dataset, fold, model, pc_idx):

- `r2_test[pc]` — `sklearn.metrics.r2_score(y_test_pca[:, k], y_hat[:, k])`
- `mse_test[pc]`
- `pearson_r[pc]`

Aggregate scalars per (dataset, fold, model):

- `mean_r2_top20` — mean R² over k ∈ [0, 20)
- `mean_r2_mid20` — k ∈ [20, 40)
- `mean_r2_tail40` — k ∈ [88, 128)
- `sum_r2_cumulative` — curve indexed by k (stored as array)

## 4. Per-PC properties (computed once per dataset+fold)

From the y-PCA fit on train pseudobulk logFC matrix:

- `explained_variance_ratio[k]` — PCA attribute
- `loading_sparsity[k]` — ratio `max|loading| / mean|loading|` (Gini-like) of PC_k's gene loadings
- `top_gene_is_de[k]` — fraction of top-20 gene loadings that fall in the global top-20 DE gene panel (from PRESAGE degs)
- `fold_stability[k]` — for a given (dataset, k), std across folds of loading cosine similarity

## 5. Implementation plan

### 5.1 New standalone script

`experiments/scripts/per_pc_regression.py` — Hydra entry reusing `tabpfn_multiview_*_perturbseq` / `tabicl_multiview_*_perturbseq` configs. Reuses the same feature-construction helpers as `probe_tfm_representations.py` (`_build_rna_logfc_adata`, `_build_pickle_modality_table`, concat-X + y-PCA) so feature and split logic match.

Pipeline:

1. Load adata via datamodule.
2. Build concat `x_train_pca`, `x_val_pca`, `x_test_pca` (same as Q3 script).
3. Fit y-PCA on train → `y_train_pca`, `y_val_pca`, `y_test_pca` (128 components).
4. Pick model group from CLI override (`probe.model_group=baselines|tabpfn|tabicl`).
5. For each PC `k` in 0..127: fit the model(s), predict on test (and val for stability check), record per-PC `R²`.
6. Compute PC properties (explained_variance, loading_sparsity, top_gene_is_de) once per run.
7. Log per-PC arrays to wandb (as tables), save pickle with full per-PC arrays.

### 5.2 Model group selector

One new config group `experiments/configs/per_pc/{baselines,tabpfn,tabicl}.yaml` OR a single CLI knob `probe.model_group=…`. Simpler: CLI knob — no new config files needed.

### 5.3 Smoke-test round

Run a single fold on `baselines` mode first (fast, verifies pipeline). Then one fold each on `tabpfn` and `tabicl` to check API + wall-time estimate.

## 6. Launch

### 6.1 Exact CLI

Per model group, one Hydra multirun over 3 datasets × 5 folds:

```bash
# Baselines (mean, ridge, catboost) — fast
for CFG in tabicl_multiview_nadig_hepg2_perturbseq tabicl_multiview_nadig_jurkat_perturbseq tabicl_multiview_replogle_rpe1_essential_unfiltered_perturbseq; do
  python experiments/scripts/per_pc_regression.py \
    --config-name "$CFG" --multirun \
    launcher=slurm \
    hydra.launcher.exclude=gpu-h-2 \
    logger.project=tfm_per_pc_ablation \
    data.split_id=0,1,2,3,4 \
    +probe.model_group=baselines
done

# TFM arms — slower, same CLI with probe.model_group=tabpfn / tabicl
```

Note: we pick the TabICL configs for `baselines` + `tabicl` and the TabPFN configs for `tabpfn`. In all cases the model hyperparameters come from the corresponding multiview baseline (same `tabpfn_regressor.n_estimators`, same `tabicl_regressor.norm_methods`, etc.) so per-PC numbers reflect what the full pipelines actually use.

### 6.2 Launcher

`experiments/scripts/submit_per_pc_ablation_parallel.sh` — mirrors Q3's `submit_probing_ablation_parallel.sh` with 3 arms instead of 6.

### 6.3 Expected per-job runtime

- `baselines`: ~5 min (128 PCs × {mean + ridge + catboost}; catboost is the cost)
- `tabpfn`: ~15–30 min (128 × ~10s)
- `tabicl`: ~10–20 min (128 × ~5s)

45 jobs × parallel limit 5 → wall ~1 hour total.

## 7. Analysis plan

1. **Main figure**: per-PC R² line plot, 3 datasets × 3 panels (top-20 PCs, mid PCs, tail PCs), one line per model. Expect:
   - Top PCs: ridge ≈ catboost ≈ TFM (the "easy linear" regime the manuscript hints at)
   - Mid PCs: TFM > ridge; catboost somewhere between
   - Tail PCs: everything near noise floor, TFM gains attenuate

2. **Model-gap vs PC index**: scatter plot of `Δ(TFM − ridge)` against `explained_variance_ratio[k]` and against `top_gene_is_de[k]`. If TFM gains concentrate on PCs with high DE enrichment but low variance → strong Q4 result. If they spread uniformly or concentrate on high-variance PCs → weaker.

3. **Cumulative R² curve**: for each model, plot `sum_{k=0..K-1} R²[k] · explained_variance_ratio[k]` as K grows. Integrates variance-weighted per-PC performance to a scalar per model, comparable to the manuscript's aggregate metrics.

4. **Cross-reference Q2**: PCs where TFMs beat ridge the most should correspond to the PCs that are most affected by Q2's tail/random-projection interventions.

## 8. Expected outcomes & their interpretations

| Observation | Interpretation |
|---|---|
| TFM ≫ ridge only on mid/tail PCs with high DE enrichment | **Q4's strongest outcome**: TFMs mine biologically meaningful signal in variance-weak directions where linear models fail. Refines the manuscript's "approximately linear in PCA" into "linear on top, non-linear on mid." |
| TFM ≫ ridge uniformly across all PCs | TFMs are globally better; the geometric reduction story (Q2) carries most of the narrative, per-PC structure is a red herring. |
| TFM ≈ ridge, TFM > catboost | Tree models are the problem — TFMs don't bring non-linearity so much as better sample-efficiency at this scale. |
| TFM = ridge = catboost everywhere | 128 PCs is already the saturating regime; per-PC structure adds nothing. Suggests cutting y_pca_n_components is safe. |
| TFM wins only on tail PCs AND those PCs have no DE enrichment | TFM is fitting to noise in the tail. Gain is not biologically meaningful. Would be a negative result worth reporting. |

## 9. Open items / follow-ups

- **Elastic net / kernel ridge**: skipped for scope. Add only if ridge vs catboost delta is larger than expected and we want to characterise the interpolation between them.
- **CD4 GW extension**: same script ports trivially; only worth running once the pseudobulk result lands.
- **Per-PC uncertainty calibration**: TabPFN/TabICL emit variance per prediction — an extension could compare calibration curves per PC.
- **Overlap with Q2**: Q2 tested what happens when we replace the top-variance subspace; Q4 tests the value of each dimension *within* the top subspace. Together they triangulate where the signal lives.

## 10. Why this answer can't come from existing Q1/Q2 runs

- Q1/Q2 artifacts save `mean_pca` (128-d TFM predictions) and `true_pca` for val/test in the **per-modality** split_tables. In concat mode (used by baselines and Q1/Q2 runs), those per-modality tables are empty — only gene-space predictions survive. Reconstructing per-PC predictions from gene-space requires re-applying the y-PCA transform and the per-PC R² then depends on reconstruction error, not the raw per-component regression skill.
- `mean_r2[pc]` in Q4 measures per-PC regression quality directly at the component level. That's not recoverable from any existing artifact.

So Q4 requires new runs, though the same amount of compute as Q2 (~150 jobs) buys much richer per-component data.

---

## Changelog

- **2026-04-19**: Plan drafted (Q3 campaign still in flight).
