# Raw Results CSVs

Raw per-fold / per-seed values for every result shown in the paper, dumped
from cluster result directories so the repo stays self-contained when W&B
access is gone.

Regenerate with:

```bash
python paper/scripts/dump_raw_results.py
```

The script walks `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/`
(plus zscape's separate directory) and writes one CSV per topic.

## Files and their corresponding paper artefacts

| CSV | Paper artefact | Source dirs |
|---|---|---|
| `pseudobulk_perturbseq_raw.csv` | Table `tab:pseudobulk_perturbseq`, Fig `fig:pseudobulk_boxplots`, Fig `fig:pseudobulk_summary` (Perturb-seq features) | `mean-bootstrap-presage-perturbseq/`, `catboost_topmodalities/`, `presage_reproducible_perturbseq/`, `tabicl-presage-perturb-seq/`. scGPT/scLAMBDA from inline records in `make_pseudobulk_boxplots.py` (these were run via the older `cross_modal_perturbation` project). |
| `pseudobulk_multimodal_raw.csv` | Table `tab:pseudobulk_multimodal`, Fig `fig:pseudobulk_multimodal` | `presage_reproducible5/`, `tabicl_best_recipes/`, `presage_final/` (TabPFN), `catboost_topmodalities/` |
| `pct_train_sweep_raw.csv` | Fig `fig:pct_train_sweep` (data efficiency) | `pct_train_sweep/` (pct<1.0) + `presage_final/` (pct=1.0 anchor) |
| `cd4_gw_raw.csv` | Table `tab:cd4_gw`, Fig `fig:cd4gw_destats_boxplots` | `cd4_gw_final_filter_pooled/` |
| `cd4_gw_destats_raw.MISSING.txt` | Table `tab:cd4_gw_destats` | (data dir removed; values frozen in `cd4_gw_destats_results.tex`) |
| `zscape_raw.csv` | Table `tab:zscape`, Fig `fig:zscape_per_timepoint` (fold-level summary) | `/hpc/projects/icd.fast.ops/multpert/zscape/results_timepoint_strict/` |
| `zscape_per_condition_raw.csv` | (more granular) — per (perturbation, timepoint) Spearman/r² values per fold | same as above |
| `supportset_ablation_raw.csv` | Table `tab:supportset_ablation`, Fig `fig:supportset_ablation` | `tfm_supportset_random/`, `tfm_supportset_fps/`, `presage_final_perturbseq/` (pct=1.0 baseline) |
| `geometry_ablation_raw.csv` | Figure `fig:geometry_ablation` (output-space decomposition ablation) | `tfm_decomp_ablation/` |
| `probe_tfm_representations_raw.csv` | Tables `tab:probe_tfm_representations`, `tab:probe_tfm_representations_tabicl` | `tfm_probe_ablation/{config}_fold{k}/probe_results.json` |
| `cell_eval_openproblems_perdrug_raw.csv` | Tables `tab:cell_eval_openproblems`, `tab:ot_vs_nn` (per-drug rows) | `openproblems_hvg2k/cell_eval/all_per_drug_results.csv` |
| `cell_eval_openproblems_agg_raw.csv` | (per-(model, donor, cell_type) aggregate stats: count, mean, std, etc.) | `openproblems_hvg2k/cell_eval/all_agg_results.csv` |
| `cell_eval_hvg5k_perdrug_raw.csv` | Table `tab:cell_eval_hvg5k` (per-drug rows) | `openproblems_hvg/cell_eval/all_per_drug_results.csv` |
| `cell_eval_hvg5k_agg_raw.csv` | (aggregate stats) | `openproblems_hvg/cell_eval/all_agg_results.csv` |
| `context_sweep_perdrug_raw.csv` | Fig `fig:context_sweep` (per-drug rows across context fractions) | `openproblems_hvg/cell_eval_subsample/all_per_drug_results.csv` |
| `context_sweep_agg_raw.csv` | (aggregate stats) | `openproblems_hvg/cell_eval_subsample/all_agg_results.csv` |
| `pca_sweep_raw.csv` | Fig `fig:pca_sweep` (input/output PCA dim sweep on Jurkat) | `autoresearch/nadig_jurkat_v5/jurkat_v5_results.tsv` (filtered to `best3b_ypca` + `best3b_xpca`) |
| `modality_loo_raw.csv` | Fig `fig:modality_loo` (modality LOO ablation, 2 TFMs × 2 datasets × 7 conditions × 5 folds) | `modality_loo_perturbseq/` (perturbseq variant — drops one of the 6 top modalities while keeping cross-cell-line Perturb-seq pseudobulks) |

### Inline tables (not in `tables/`)

Two paper labels are inline LaTeX tables hand-written in the section files
rather than `\input{}`-ed from `tables/`. They are not separately dumped:

- `tab:bootstrap_gap` (`appendix.tex`): Bootstrap vs. best-learned-model
  relMSE gap. Reconstructible from `pseudobulk_perturbseq_raw.csv` (filter
  to `model in {"Bootstrap", "TabICL", "TabPFN"}` and compute the per-dataset
  ratio).
- `tab:zscape_tp_stats` (`appendix.tex`): per-timepoint dataset descriptive
  stats (cells profiled, retained cell types, perturbations, rows).
  Hard-coded — these come from the source AnnData, not from any model run.

## Schema notes

### Pseudobulk / CD4 GW / sweep tables
Wide-form CSV — one row per (model, dataset, fold) — with all `paper_*`
gene-expression metrics as columns:

- `paper_relative_mse_top20_de`, `paper_cosine_top20_de`,
- `paper_phenocopy_auroc`, `paper_phenocopy_recall_at_10`,
- variants on `top200`, `unionde`, and `geom_knn_*`.

`run_dir` records the originating cluster directory hash so values can be
traced back to specific runs.

### Probe (`probe_tfm_representations_raw.csv`)
Long-form — one row per (backend, dataset, fold, rep, split, task, metric).
The `rep` column is one of `x_pca` / `mean_pca` / `hidden_emb`; `split`
is `train_to_val`, `train_to_test`, or `val_to_test`; `task` is one of
`P1_y_pca` / `P2_top_de` / `P3_phenocopy` / `P4_de_direction`.

### Cell-eval (`*_perdrug_raw.csv`)
Per-drug rows from the cell-eval pipeline. The set of metrics columns is
the full output of the OpenProblems benchmark: `pearson_delta`,
`de_spearman_sig`, `de_direction_match`, `de_sig_genes_recall`,
`discrimination_score_cosine`, `pearson_edistance`, plus overlap/precision
at multiple cutoffs and standard regression metrics.

### Cell-eval (`*_agg_raw.csv`)
Aggregate stats per (model, donor, cell_type). The first column
(`statistic`) labels the row as `count`, `null_count`, `mean`, `std`,
`min`, `max`, etc. — so reconstructing mean ± SEM is a one-liner.

### zscape (`zscape_raw.csv`)
One row per (model, fold, metric) — `metric` is `spearman`, `r2`, etc.,
with `mean`, `std`, `median`, `n_conditions` columns aggregating across
the conditions in that fold.

### zscape (`zscape_per_condition_raw.csv`)
One row per (model, fold, perturbation, phenotype/timepoint) with
`spearman`, `spearman_pval`, `r2`, `n_cell_types`.

## Coverage notes (as of 2026-04-28)

- `pseudobulk_perturbseq_raw.csv`: 198/200 expected (Bootstrap and PRESAGE
  each missing 1 K562 GW fold).
- `pseudobulk_multimodal_raw.csv`: 148/150 expected (same gap).
- `pct_train_sweep_raw.csv`: 398/400 — 2 PRESAGE K562 GW folds still
  re-running with 48h timeout (jobs 31482770/31482771).
- `cd4_gw_raw.csv`: 65/70 — 5 PRESAGE D1 folds rerunning (array 31492106).
- `cd4_gw_destats_raw.MISSING.txt`: data dir removed before this dump;
  see the tombstone file for context.

## Re-running

To pick up new runs after a SLURM batch finishes, just rerun the script:

```bash
python paper/scripts/dump_raw_results.py
```

The script is idempotent — it overwrites the CSVs from scratch each time.
