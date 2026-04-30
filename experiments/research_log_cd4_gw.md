# CD4 Genome-Wide Benchmark — Research Log

**Current campaign**: Within-donor rebuild of `cd4_gw_d1` and `cd4_gw_d2` with (i)~`ontarget_significant` perturbation filter, (ii)~pool-by-perturbation before normalization, (iii)~3 k HVG ∪ target genes panel, (iv)~co-expression embeddings flipped on by default. **Bootstrap dropped** (pool-by-pert collapses within-pert variance → bootstrap degenerates to deterministic oracle).
**W&B project**: `cd4_gw_final_filter_pooled`
**Results directory**: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/cd4_gw_final_filter_pooled/`

Earlier (non-pooled) campaign: `cd4_gw_final_filter` (same filter + gene panel, but normalize+log1p per guide, mean over ~2 guides per pert at model time). Kept on disk for comparison.

---

## 1. Why rebuild?

Prior iterations (DE-stats `cd4_gw_d1_destats`, earlier `cd4gw_final`) produced degenerate metrics (cosine ≈ -0.04, relative MSE ≈ 0.99) across every learned model. Several rounds of investigation showed:

1. The DE-stats pipeline relies on a `.X = log_fc + ntc_mean` trick that is subtly incompatible with how the evaluator/model preprocessing treat standard Perturb-seq pseudobulk. Rather than patch the trick, the cleanest move is to use the same processing recipe as Nadig/Replogle and evaluate on log1p pseudobulk.
2. Auxiliary files for effect-filter stratification were missing (`ncells_per_perturbation_seed_*.json`, etc.) — not required by headline metrics but confirmed the dataset wasn't dropped into the standard slot on disk.
3. An earlier pipeline bug treated the real gene `CTRL` as a control label; this had been patched in `normalize_perturbation_label` but the legacy workaround (pin CTRL to train) is obsolete and must not be re-introduced.

So: start over from `/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.pseudobulk_merged.h5ad`, rebuild both donors the standard way, rerun all 8 models.

## 2. Scope

- **Within-donor only.** 1 donor at a time, 5 random perturbation-disjoint 60/20/20 splits, predict on held-out perturbations. No cross-donor work in this campaign.
- **Both donors.** D1=CE0008162 and D2=CE0006864.
- **Condition.** Stim48hr only (strongest signal).
- **Quality filter.** Only guides with `keep_for_DE=True`.

## 3. Source data

- Guide-level pseudobulk: `/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.pseudobulk_merged.h5ad` (278,684 guide rows × 18,129 genes; donors D1/D2 and two others; conditions Rest/Stim8hr/Stim48hr).
- DESeq2 stats: `/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.DE_stats.h5ad` (used to derive DEG cache by descending `|log_fc|`, top 2000 per perturbation).

## 4. Processing recipe

Script: `scripts/process_cd4_gw_singlecell.py`

Per donor:
1. From `GWCD4i.DE_stats.h5ad` Stim48hr slice (11 281 perturbations total), take the **7 193 perturbations with `obs["ontarget_significant"] == True`** — these are the perturbations where the knockout significantly downregulated its own target gene.
2. Filter pseudobulk to `donor_id == DONOR` & `culture_condition == "Stim48hr"` & `keep_for_DE == True`.
3. Build `obs["perturbation"]` = `perturbed_gene_name`, with `guide_type == "non-targeting"` mapped to `"control"`. Keep only rows where `perturbation == "control"` OR the perturbation is in the 7 193 significant set. (`CTRL` — the real gene — does **not** survive this filter on either donor, because the CTRL knockout didn't significantly downregulate CTRL itself. No need to special-case it.)
4. Set `var_names = obs["gene_name"]`, make unique.
5. **Pool raw guide counts by perturbation** (`sc.get.aggregate(func="sum", by="perturbation")`): one row per perturbation, including one `"control"` row built from all NTC guides pooled together. This replaces the earlier "per-guide normalize + log1p + mean across ~2 guides" recipe and is the key change that tightens the per-perturbation target estimate.
6. `sc.pp.normalize_total(target_sum=1e4)` + `sc.pp.log1p` on the pooled counts.
7. **Gene panel** = union of (top-3 000 HVGs via `sc.pp.highly_variable_genes(n_top_genes=3000)` on the pooled adata) and (the 7 193 significant target genes ∩ `var_names`). Yields ~9 k genes per donor (|HVG| = 3 000, |target ∩ var_names| = 7 176, |union| ≈ 8 918 / 8 913).
8. Write `perturb_processed.h5ad` to `/hpc/projects/icd.fast.ops/multpert/presage/data/cd4_gw_d{1,2}/`.
9. Build DEGs from `DE_stats.h5ad` (Stim48hr), restricted to the final gene panel: for each retained perturbation, rank genes by descending `|log_fc|` and store top 2 000 as `degs/merged.degs.json`.

### Resulting dataset sizes (pooled variant)

| Donor | Rows (1 per pert, incl. 1 control) | Genes (n_vars) | Non-control perts |
|-------|-----------------------------------|----------------|-------------------|
| D1    | 6 934                             | 8 918          | 6 933             |
| D2    | 7 002                             | 8 913          | 7 001             |

A few significant targets in the global 7 193 set are absent from each donor's pseudobulk guide list (260 missing in D1, 192 in D2), so the per-donor non-control count is below 7 193.

### Bootstrap dropped from this variant

With 1 row per perturbation (including the control row), `BootstrapErrorModel`'s hierarchical resampling within each perturbation-label group degenerates to deterministic sampling (`rng.choice(indices, size=1, replace=True)` always returns the same row). The oracle row would trivially hit cosine = 1.0 / rel.MSE = 0.0 and stop being an interpretable noise ceiling. Bootstrap is intentionally excluded from the submission script for the pooled variant.

## 5. Splits

Live at `/hpc/projects/icd.fast.ops/multpert/presage/splits/cd4_gw_d{1,2}_random_splits/seed_{0..4}.json`.

Each JSON: `{"train": [...], "val": [...], "test": [...]}` with 60/20/20 of unique non-control perturbation names. `"control"` always added to train.

Current splits (regenerated against the new `ontarget_significant`-filtered perturbation sets):
- D1: 4 160 train + 1 387 val + 1 386 test (+ `"control"` in train)
- D2: 4 201 train + 1 400 val + 1 400 test (+ `"control"` in train)

Note: `CTRL` (the real gene) is filtered out by the `ontarget_significant` step (see §4) and is no longer a special case anywhere in the pipeline.

## 6. Co-expression embedding as default

`use_coexpression_embedding: true` is set directly in each tabular config:
- `experiments/configs/catboost_topmod_cd4_gw_d{1,2}_perturbseq.yaml`
- `experiments/configs/tabicl_multiview_cd4_gw_d{1,2}_perturbseq.yaml`
- `experiments/configs/tabpfn_multiview_cd4_gw_d{1,2}_perturbseq.yaml`

CatBoost additionally needs `concat_modality_features: true` for the flag to take effect — coexpression is only injected in the concat branch (`catboost_multiview.py:727-762`). Both flags are now set in the CatBoost configs.

`coexpression_source: train_logfc` (the base default). This is a baked-in benchmark choice — no CLI override required.

### How the co-expression feature is computed

`_build_coexpression_feature_map` (`tabicl_multiview.py:938-1001`) with the `train_logfc` source:
1. Subset the per-perturbation log_fc matrix `gene_matrix` to the current fold's training perturbations → `(n_train_perts, n_genes)`.
2. PCA with `n_components=x_pca_n_components` on that matrix (taking `components_.T` gives a per-gene embedding of shape `(n_genes, n_components)`).
3. For each perturbation (train + val + test), feature vector = its target gene's embedding.
4. If a perturbation's target gene is not in `var_names`, that perturbation gets zero-fill in the concat pipeline.

### Equivalent / alternative sources

| Source | Input to PCA | What it captures |
|---|---|---|
| `train_logfc` (default — used for the benchmark) | per-perturbation pseudobulk means, train split only | Cross-perturbation response co-variation |
| `ntc_controls` (alt option in our code) | NTC guide pseudobulk rows, control only | Baseline co-expression in unperturbed cells |
| (PRESAGE's default `coexpression` mode) | all training guide rows, perturbed + NTC | Guide-level variation: baseline + perturbation mixed |

PRESAGE internally uses **both** `train_logfc`-style (called `transpose_matrix` inside `PRESAGE/src/presage.py:736-764`) AND the all-training-guides `coexpression` mode, stacked as two channels into a downstream node2vec graph step. Our tabular models pick one; we chose `train_logfc` since it isolates cross-perturbation response signal cleanly and matches what the `_build_rna_logfc_adata` helper already produces.

## 7. Models and resources

7 models × 2 donors × 5 folds = **70 jobs** (Bootstrap dropped, see §4).

| Model | Config(s) | Timeout | Memory |
|-------|-----------|---------|--------|
| Mean Baseline | `mean_baseline_cd4_gw_d{1,2}` | default | default |
| CatBoost Multi (+Pseq) | `catboost_topmod_cd4_gw_d{1,2}_perturbseq` | default | default |
| TabICL Multi (+Pseq) | `tabicl_multiview_cd4_gw_d{1,2}_perturbseq` | default | default |
| TabPFN Multi (+Pseq) | `tabpfn_multiview_cd4_gw_d{1,2}_perturbseq` | default | default |
| PRESAGE (+Pseq) | `presage_cd4_gw_d{1,2}_perturbseq` | **2160 min (36 h)** | **256 GB** |
| scGPT | `scgpt_cd4_gw_d{1,2}` | **2160 min (36 h)** | **256 GB** |
| scLAMBDA | `sclambda_cd4_gw_d{1,2}` | **2160 min (36 h)** | **256 GB** |

## 8. Submission scripts

- `scripts/submit_cd4_gw_smoke_pooled.sh` — smoke sweep on Mean + TabICL (20 jobs) to validate the pool-by-pert variant before committing. Submitted first.
- `scripts/submit_cd4_gw_rest_pooled.sh` — remaining 5 models (CatBoost, TabPFN, PRESAGE, scGPT, scLAMBDA) × 2 donors × 5 folds = 50 jobs. Submitted after smoke sweep numbers looked sane.

Both use `logger.project=cd4_gw_final_filter_pooled` and `hydra.launcher.timeout_min=2160 hydra.launcher.mem_gb=256` for scGPT / scLAMBDA / PRESAGE.

## 9. Smoke-sweep result (Mean + TabICL, 10 runs each)

Pooled vs the earlier non-pooled variant, same filter + panel:

| Model | Variant | Rel.MSE ↓ | Cosine ↑ | AUROC ↑ | Recall@10 ↑ |
|-------|---------|-----------|----------|---------|-------------|
| Mean  | pooled | **0.865 ± 0.018** | −0.027 ± 0.072 | 0.500 | 0.007 |
| Mean  | non-pooled | 0.971 ± 0.004 | +0.077 ± 0.033 | 0.501 | 0.007 |
| TabICL | pooled | **0.866 ± 0.020** | −0.033 ± 0.018 | 0.532 ± 0.007 | 0.017 |
| TabICL | non-pooled | 0.965 ± 0.006 | −0.029 ± 0.014 | 0.534 ± 0.010 | 0.018 |

Read-off: pooling drops relative MSE by ≈ 0.10 absolute (target is tighter, per-pert variance lower). Cosine / AUROC / Recall are essentially unchanged → directional information the models recover is the same.

## 10. Aggregation

`paper/scripts/make_cd4_gw_final_table.py` — reads from `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/cd4_gw_final_filter_pooled/`, pools across 2 donors × 5 folds = 10 runs per model, writes `paper/tables/cd4_gw_results.tex`. Best learned model per column bold, second-best underlined; Mean is the lone baseline (Bootstrap dropped).

Figures: re-run the within-donor cells of `notebooks/cd4_gw_benchmark.ipynb` with `RESULTS_ROOT = .../cd4_gw_final_filter_pooled`.

## 11. Key files

| Path | Role |
|------|------|
| `scripts/process_cd4_gw_singlecell.py` | Data processing (pool-by-pert before normalization) |
| `scripts/submit_cd4_gw_smoke_pooled.sh` | Smoke sweep (Mean + TabICL) |
| `scripts/submit_cd4_gw_rest_pooled.sh` | Full rest of sweep (5 models × 2 donors × 5 folds) |
| `experiments/configs/{catboost_topmod,tabicl_multiview,tabpfn_multiview}_cd4_gw_d{1,2}_perturbseq.yaml` | Co-expression flipped on; CatBoost additionally has `concat_modality_features: true` |
| `experiments/configs/{mean_baseline,presage,scgpt,sclambda}_cd4_gw_d{1,2}*.yaml` | No changes |
| `experiments/configs/data/transcriptomics/presage/cd4_gw_d{1,2}.yaml` | Data config (no edits needed) |
| `/hpc/.../presage/data/cd4_gw_d{1,2}/` | Pooled processed data (1 row per pert + 1 control row) |
| `/hpc/.../presage/splits/cd4_gw_d{1,2}_random_splits/` | Splits, regenerated against pooled pert sets |
| `paper/scripts/make_cd4_gw_final_table.py` | Aggregator pointed at `cd4_gw_final_filter_pooled` |
| `paper/tables/cd4_gw_results.tex` | Paper table (overwritten on each aggregation) |
| `notebooks/cd4_gw_benchmark.ipynb` | Figures (re-executed with new RESULTS_ROOT) |

## 12. Key issues resolved (LEARNINGS.md reference)

- **`CTRL` is a real gene, not a control.** `normalize_perturbation_label` already excludes `"ctrl"` from control aliases (`src/ops_multi_modal/utils/preprocessing.py:42-50`). Processing script only maps `guide_type=="non-targeting"` → `"control"`. With the new `ontarget_significant` filter, CTRL is excluded automatically because its knockout wasn't effective; no special-casing needed.
- **`concat_modality_features` must be set for CatBoost to actually use `use_coexpression_embedding`.** Both flags now enabled in `catboost_topmod_cd4_gw_d{1,2}_perturbseq.yaml`.
- **Hydra multirun dir collisions** — always stagger parallel `&` submissions with `sleep 2`.
- **scGPT OOM on 128 GB** — use 256 GB.
- **PRESAGE timeout on 24 h** — use 36 h (prior runs hit the wall without writing metrics).

## 13. Previously tried (superseded, kept here for reference)

- `cd4_gw_d1_destats` (DE-stats targets with `.X = log_fc + ntc_mean`) — abandoned; semantics mismatch.
- `cd4gw_d1_destats_ypca64` / `cd4gw_d1_destats_ypca200` (y-PCA sweeps on destats) — no meaningful effect; flat target spectrum.
- `cd4gw_plus_topmod` (add ESM/BioGPT/CellProfiler etc.) — no gain; 6-mod Perturb-seq baseline is sufficient.
- `cd4gw_crossdonor` (train D1/D2, predict D3) — orthogonal concern; not part of this campaign.
- `cd4_gw_final_twodonors` — earlier within-donor rebuild without the `ontarget_significant` filter. Replaced by `cd4_gw_final_filter`.
- `cd4_gw_final_filter` — within-donor rebuild with `ontarget_significant` filter and 3 k HVG ∪ target-gene panel, but normalize-per-guide + mean-across-guides at model time. Replaced by `cd4_gw_final_filter_pooled` to address high per-pert target variance.

## 14. Status (as of 2026-04-23)

- [x] Step 1 — reprocess D1 and D2 (pool-by-pert pipeline)
- [x] Step 2 — regenerate splits against pooled pert sets
- [x] Step 3 — bake co-expression default + catboost concat flag
- [x] Step 4 — smoke sweep (Mean + TabICL, 20 jobs, 10/10 each)
- [x] Step 5 — submit scripts for smoke + rest of sweep
- [ ] Step 6 — full 70-job submission: **60/70 complete**. Remaining: 10 PRESAGE folds (5 D1 at ~22 h elapsed on a 36 h wall, 5 D2 at 4–16 h). Expect PRESAGE to land within the next ~10–15 h. All other models (Mean, CatBoost, TabICL, TabPFN, scGPT, scLAMBDA) are 5/5 on both donors.
- [ ] Step 7 — aggregate + paper table (ready to run once PRESAGE lands)
- [ ] Step 8 — rebuild notebook figures + final log entry

## 15. Effect-size comparison: CD4 GW vs K562 GW (2026-04-30)

Why this matters. CD4 GW headline metrics sit close to the Mean baseline (TabPFN cosine +0.108, all others ≈ −0.03). Earlier hypotheses for the gap vs cell-line Perturb-seq invoked pooling noise and donor variability, but neither survives scrutiny: the processing chain `sum-counts-across-guides → normalize_total → log1p` operates on raw guide-level pseudobulk and is mathematically identical to summing all cells across guides directly (no within-guide normalization is applied first; verified on `GWCD4i.pseudobulk_merged.h5ad`, which has integer-valued counts with row sums spanning 23k–2.3M); median cells/guide is 49 (mean 79, IQR 17–100), so total cells per perturbation is comparable to or higher than cell-line screens; and the campaign uses **within-donor splits** (§5), so cross-donor variability does not enter any single evaluation. The remaining explanation is that the underlying logFC effect sizes are simply much smaller in CD4 GW than in K562 GW.

Inputs used (per-perturbation logFC matrix, control as reference):
- **K562 GW**: cached pseudobulk DataFrame at `/hpc/projects/icd.fast.ops/multpert/presage/cache/perturbseq_pseudobulk/replogle_k562_gw_pseudobulk.pkl` (already in logFC form).
- **CD4 GW D1 / D2**: `perturb_processed.h5ad` log-normalized expression with the `control` row subtracted from each perturbation row.

| Metric | K562 GW | CD4 GW D1 | CD4 GW D2 |
|--------|---------|-----------|-----------|
| Perturbations × genes | 9 866 × 8 248 | 6 933 × 8 918 | 7 001 × 8 913 |
| logFC mean | −0.0123 | −0.0018 | −0.0013 |
| logFC median | −0.0014 | −0.0004 | −0.0003 |
| **logFC std** | **0.194** | **0.069** | **0.060** |
| \|logFC\| mean | 0.119 | 0.041 | 0.036 |
| \|logFC\| median | 0.077 | 0.025 | 0.023 |
| % \|logFC\| < 0.1 | 59.4 % | 91.0 % | **93.3 %** |
| % \|logFC\| < 0.5 | 97.9 % | 99.9 % | 99.9 % |
| Per-pert std across genes (mean) | 0.168 | 0.063 | 0.055 |
| Per-gene std across perts (mean) | 0.176 | 0.057 | 0.050 |

Read-off. K562 GW logFC std is **≈ 3.2 × higher** than CD4 GW D2; the fraction of perturbation-gene entries inside ±0.1 jumps from 59 % (K562 GW) to 93 % (CD4 GW D2). Per-perturbation std across genes (i.e., how spread-out a single perturbation's response is) is also ≈ 3 × tighter on CD4. The two donors are within ~10 % of each other on every statistic; D2 is marginally weaker than D1.

Implication. The dominant factor behind the modest CD4 GW headline metrics is biological signal weakness — most genome-wide knockouts in primary CD4⁺ T cells produce essentially null transcriptomic responses at the pseudobulk level, leaving very little for any model to predict. K562 GW (already noted in `LEARNINGS.md` §"K562 Dataset Characteristics" as low-SNR with logFC std ≈ 0.06 on the *essential* subset and 0.194 here on the genome-wide set) is roughly the upper bound on what to expect from a genome-wide design; CD4 GW sits a further 3 × below that. The pooling-noise / donor-variability framing in `paper/sections/results.tex:43` should be tightened accordingly.

Reproducer (one-shot, ~30 s):
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python - <<'PY'
import pickle, anndata as ad, numpy as np
df = pickle.load(open('/hpc/projects/icd.fast.ops/multpert/presage/cache/perturbseq_pseudobulk/replogle_k562_gw_pseudobulk.pkl','rb'))
def report(name, lfc):
    f = lfc.ravel()
    print(name, 'std=%.4f' % f.std(), '|mean|=%.4f' % np.abs(f).mean(),
          'pct<0.1=%.1f%%' % ((np.abs(f)<0.1).mean()*100))
report('K562 GW', df.values.astype(np.float64))
for nm, p in [('CD4 D1','cd4_gw_d1'), ('CD4 D2','cd4_gw_d2')]:
    a = ad.read_h5ad(f'/hpc/projects/icd.fast.ops/multpert/presage/data/{p}/perturb_processed.h5ad')
    X = (a.X.toarray() if hasattr(a.X,'toarray') else np.asarray(a.X)).astype(np.float64)
    ctrl = X[(a.obs['perturbation']=='control').values].mean(0)
    report(nm, X[(a.obs['perturbation']!='control').values] - ctrl)
PY
```

## 16. Library design + QC statistics (Zhu et al. 2025, GWCD4i) — 2026-04-30

Added to complement §15: the upstream library and QC numbers, sourced from the Zhu/Dann data-sharing README ([data_sharing_readme.md](https://github.com/emdann/GWT_perturbseq_analysis_2025/blob/master/metadata/data_sharing_readme.md)) and computed directly off `/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.pseudobulk_merged.h5ad`.

### Library design (across all donors/conditions, targeting guides only)

- 24 970 unique targeting sgRNAs against **12 732 unique target genes**.
- **Guides per gene: mean 1.96, median 2, max 3.** Distribution: 12 204 genes with 2 guides, 511 with 1, 17 with 3, 1 with 0.
- 11 018 NTC pseudobulk rows across the dataset (≈ 4 guides × donors × conditions, plus replicates).

### QC filter cascade (Zhu et al. definitions)

| Flag | Meaning |
|---|---|
| `keep_min_cells` | passes minimum cell count per pseudobulk |
| `keep_total_counts` | passes minimum total UMI count per pseudobulk |
| `keep_effective_guides` | guide is t-test significant vs. NTC (knockdown actually worked) |
| **`keep_for_DE`** | combined: passes all above (this is the upstream filter we apply in §4) |
| `keep_test_genes` | perturbed gene itself passes criteria for DE testing |
| **`ontarget_significant`** | DE-significant on-target knockdown at 10 % FDR (gene-level, after pseudobulk DE; this is our §4 step 1 filter) |

`keep_for_DE` passes 235 064 / 278 684 = **84.4 %** of pseudobulk rows. Stacking `ontarget_significant` on top reduces the 11 281 candidate perturbations down to **7 193** that we use in the benchmark — i.e. only the perturbations whose own knockout was DE-significant.

### Per-donor pseudobulk (Stim48hr, after `keep_for_DE`)

| | D1 (CE0008162) | D2 (CE0006864) |
|---|---|---|
| Targeting guide rows | 19 795 | 20 779 |
| NTC guide rows | 944 | 970 |
| Unique target genes (post-QC) | 11 154 | 11 293 |
| **Guides per gene** | mean 1.55, median 2 | mean 1.63, median 2 |
| Guides/gene distribution (0 / 1 / 2 / 3) | 1 579 / 2 514 / 8 639 / 1 | 1 440 / 1 808 / 9 484 / 1 |
| **Cells per guide** | median **55**, IQR [27, 101] | median **68**, IQR [39, 108] |
| **Cells per gene (post-pool)** | median **94**, IQR [38, 168] | median **122**, IQR [58, 187] |

(Values higher than the §15 figure of "median 49 cells/guide" because §15 reported the *unfiltered* full pseudobulk; once `keep_for_DE` is applied the per-guide cell count is roughly 1.5× higher.)

### Comparison vs K562 GW (Replogle 2022)

| | CD4 GW (D1 / D2, post-QC) | Replogle K562 GW (literature) |
|---|---|---|
| sgRNAs / gene (designed) | **2** (max 3) | **5** |
| Cells per perturbation (post-pool) | **94 / 122** (median) | **~100–200** (typical) |
| Perturbations after our filters | **6 933 / 7 001** | 9 866 (cached pseudobulk) |
| **logFC std (per-pert × per-gene)** (§15) | **0.069 / 0.060** | **0.194** |

Read-off. CD4 GW carries fewer guides per gene by design (2 vs. 5), but cells per perturbation are **comparable** to K562 GW after pooling, and the post-pool target estimate is therefore similarly precise. The dominant gap remains the **3.2× weaker logFC distribution** (§15) — primary CD4⁺ T-cell biology under Stim48hr produces much smaller transcriptomic shifts per perturbation than K562 cells, regardless of guide diversity or sequencing depth.

### Reproducer

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python - <<'PY'
import anndata as ad
a = ad.read_h5ad('/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.pseudobulk_merged.h5ad', backed='r')
obs = a.obs
print('Library: %d guides / %d genes; keep_for_DE pass: %.1f%%' % (
    obs[obs.guide_type=='targeting'].guide_id.nunique(),
    obs[obs.guide_type=='targeting'].perturbed_gene_name.nunique(),
    obs.keep_for_DE.astype(bool).mean()*100))
for did, lab in [('CE0008162','D1'),('CE0006864','D2')]:
    sub = obs[(obs.donor_id==did)&(obs.culture_condition=='Stim48hr')&obs.keep_for_DE.astype(bool)]
    targ = sub[sub.guide_type=='targeting']
    g = targ.groupby('perturbed_gene_name', observed=True).guide_id.nunique()
    print(f'{lab}: genes={targ.perturbed_gene_name.nunique()}, guides/gene mean={g.mean():.2f} median={g.median():.0f}, '
          f'cells/guide median={sub.n_cells.median():.0f}, '
          f'cells/gene median={sub.groupby("perturbed_gene_name", observed=True).n_cells.sum().median():.0f}')
PY
```
