# Interp Q3 — TFM Representation Probing & Linear Separability — Research Log

**Campaign start**: 2026-04-19
**W&B project** (proposed): `tfm_probe_ablation`
**Results directory**: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/tfm_probe_ablation/`
**Linked doc**: [`interp_experiments.md`](interp_experiments.md) — tackles **Q3** (TFM representation probing & linear separability)

---

## 1. Objective

Test whether TabPFN/TabICL **construct a representation space** in which biologically meaningful structure is more linearly decodable than in the raw input (PCA of multimodal features).

### What each model exposes

| Model | Hidden-state API | Strategy |
|---|---|---|
| `TabPFN` | `TabPFNRegressor.get_embeddings(X, data_source=…)` → `(n_est, n_samples, 192)` | Fit once on `(x_train_pca, y_train_pca[:,0])`, extract train+val+test embeddings → **192-d "TFM hidden rep"**. |
| `TabICL` | none | Fall back to TFM's own **prediction vector** `mean_pca` (128-d) as "TFM prediction rep". |

Both models also share a natural baseline: **`x_query_pca`** — the concatenated per-modality PCA features fed as the TFM input. This is the fair reference point for "does the TFM actually reshape geometry?"

---

## 2. Scope

### Models (2)
- `TabPFN` — `tabpfn_multiview_*_perturbseq` (concat_modality_features=true, x_pca_n_components=64)
- `TabICL` — `tabicl_multiview_*_perturbseq` (concat_modality_features=true, x_pca_n_components=64)

### Datasets (3)
- `nadig_hepg2`
- `nadig_jurkat`
- `replogle_rpe1_essential_unfiltered`

Same as Q1 (support-set) and Q2 (output geometry). K562 excluded (runtime cost).

### Folds (5)
`data.split_id = 0,1,2,3,4`.

### Total runs
2 × 3 × 5 = **30 jobs**. Well under the 180 budget — Q3 doesn't need a condition sweep, just one probe-aware pass per (model, dataset, fold).

## 3. Representations compared

All per-perturbation, for each of the train / val / test splits:

| ID | Representation | Dim | Available for | Interpretation |
|----|----------------|-----|---------------|----------------|
| R0 | `x_query_pca` (concat PCA of modality features) | ~384 | both | Input fed to TFM — baseline |
| R1 | `mean_pca` (TFM predicted Y PCs) | 128 | both | "Prediction as representation" — TabICL's only option |
| R2 | `tfm_hidden_emb` | 192 | TabPFN only | Transformer hidden state — cleanest test of Q3 |

For TabICL, R2 is omitted (no internal API); the story for TabICL is therefore limited to "does the prediction vector itself live in a more biologically linear space than the input?". For TabPFN, R2 is the headline.

## 4. Probe tasks

All targets are derived from `y_true_pca` / `y_true_gene_space` of the same perturbations whose representations we probe — so the probe is asking **"can a linear map from rep X recover biological quantity Y?"**, not "does X leak Y's value."

| ID | Task | Target | Probe | Readout |
|----|------|--------|-------|---------|
| P1 | regression | `y_true_pca[:, :20]` (top-20 Y PCs) | Ridge (α=1.0), multioutput | mean per-component R² |
| P2 | regression | `y_true_gene[:, top20_de]` | Ridge (α=1.0), multioutput | mean per-gene R² |
| P3 | classification | phenocopy cluster ID (k-means k=10 on TRAIN y_true_pca, nearest-centroid assignment for VAL/TEST) | LogReg (multinomial, C=1) | balanced accuracy |
| P4 | classification | DE direction sign (sign of mean of top-20 DE-gene logFC, binarized) | LogReg (C=1) | AUROC |

**Fit strategy**: train the probe on TRAIN-split representations (x_train_pca, tfm_hidden_train for TabPFN, `mean_pca` is not defined on train → for P1/P2/P3/P4 on `mean_pca` we fall back to 5-fold CV over **val ∪ test** pooled). Evaluate on TEST.

This gives a clean train→test probe curve for R0 and (TabPFN) R2; for R1 we report the pooled CV as a fairness-aware alternative.

## 5. Implementation plan

### 5.1 New standalone script

`experiments/scripts/probe_tfm_representations.py` — single entry point that takes the same Hydra configs as `train.py` (e.g., `tabpfn_multiview_nadig_hepg2_perturbseq`) and runs the probe pipeline end-to-end. Reuses `_build_rna_logfc_adata`, `_build_pickle_modality_table` from `tabicl_multiview.py` (public-ish helpers) so feature/split construction exactly matches the training pipeline.

Pipeline:

1. Load `adata` via the Hydra `datamodule`.
2. Build perturbation-level logFC gene matrix via `_build_rna_logfc_adata`.
3. Build per-modality feature tables; PCA+scale each one; concat → `x_all_pca` (mirrors `_fit_concatenated`).
4. PCA on `y_train` → `y_train_pca`, transform `y_val`, `y_test` → `y_val_pca`, `y_test_pca`.
5. Dispatch on model class:
   - **TabPFN**: fit `TabPFNRegressor` on `(x_train_pca, y_train_pca[:, 0])`; call `get_embeddings(x_train_pca, 'train')` and `get_embeddings(x_query_pca, 'test')` for val/test → average over `n_estimators` axis.
   - **TabICL**: fit `TabICLRegressor` per y-PC for `K=32` components; collect `mean_pca[:, :K]` predictions for val/test (use VAL+TEST pooled CV for probes since train has no TFM prediction).
6. Build probe targets (P1–P4) from `y_true`.
7. Run probes (sklearn Ridge / LogisticRegression with defaults; standardize reps per-column before probing).
8. Log all probe metrics to wandb under `probe/{rep}/{task}/{metric}` keys. Save probe payload pickle.

### 5.2 Config knob

Add to both `tabicl_multiview_base.yaml` and `tabpfn_multiview_base.yaml`:

```yaml
# Q3 probing (read by probe_tfm_representations.py, ignored by train.py)
probe:
  enabled: true
  phenocopy_k: 10
  top_de_k: 20
  top_y_pcs: 20
  tabicl_n_components: 32  # cap for TabICL (full 128 too slow for 30 folds)
  tabpfn_y_component_for_embeddings: 0
```

Actually, simpler — keep the probe knobs in a **separate default group** so we don't pollute the base model YAMLs, which are used by many other things.

Create `experiments/configs/probe/default.yaml` and compose it into a new `probe_tfm` defaults list.

## 6. Launch

### 6.1 Exact CLI

One Hydra multirun per config, 5 folds each:

```bash
python experiments/scripts/probe_tfm_representations.py \
  --config-name <CFG> --multirun \
  launcher=slurm \
  logger.project=tfm_probe_ablation \
  data.split_id=0,1,2,3,4
```

`<CFG>` iterates over the same 6 configs as Q1/Q2:
- `tabpfn_multiview_nadig_hepg2_perturbseq`
- `tabpfn_multiview_nadig_jurkat_perturbseq`
- `tabpfn_multiview_replogle_rpe1_essential_unfiltered_perturbseq`
- `tabicl_multiview_nadig_hepg2_perturbseq`
- `tabicl_multiview_nadig_jurkat_perturbseq`
- `tabicl_multiview_replogle_rpe1_essential_unfiltered_perturbseq`

Per config: 5 folds = 5 SLURM array tasks. 6 configs × 5 = **30 jobs total**.

### 6.2 Launcher

`experiments/scripts/submit_probing_ablation_parallel.sh` — mirrors `submit_geometry_ablation_parallel.sh`'s `timeout 600 SIGKILL` pattern.

### 6.3 Expected per-job runtime

- TabPFN: ~5 min (single fit for embeddings, lightweight probes)
- TabICL: ~20–40 min (K=32 component regressors, still lightweight probes)

Much faster than the full 100% baseline since we're not running 128-component per-modality fitting with fusion.

## 7. Readouts

Per (model, dataset, fold) we log:

- `probe/x_pca/P1/mean_r2` (baseline: input-space linear probe)
- `probe/mean_pca/P1/mean_r2` (TFM prediction rep)
- `probe/hidden_emb/P1/mean_r2` (TabPFN only)
- Same for P2, P3, P4 with appropriate metrics (`mean_r2`, `balanced_accuracy`, `auroc`)
- Per-task delta: `probe/delta/P{1,2,3,4}/hidden_vs_xpca`, `probe/delta/P{1,2,3,4}/mean_vs_xpca`

Also saved to `probe_results.pkl` for downstream aggregation.

## 8. Analysis plan

1. **Headline figure**: grouped bar plot, 3 datasets × 4 tasks, showing linear probe performance for each representation. Expect `hidden_emb > mean_pca ≳ x_query_pca` if Q3's hypothesis holds for TabPFN.
2. **Linear-recovery vs full TFM**: ratio of P1 mean R² on `mean_pca` probe to the TFM's own fused cosine_top20_de from the Q1 100% baseline — does a linear map recover the target nearly as well as the TFM itself?
3. **TabPFN vs TabICL**: TabPFN has a richer hidden rep; TabICL only has predictions. If `mean_pca` alone is already strongly separable, the "TFM as non-linear feature map" story weakens; gains must come from *within* the TFM's final head, not the embedding.

## 9. Expected outcomes & their interpretations

| Observation | Interpretation |
|---|---|
| `hidden_emb` ≫ `x_pca` on P1/P2 for TabPFN | Strong Q3: TabPFN builds a representation where the prediction task is nearly linear. |
| `hidden_emb` ≈ `x_pca` | TabPFN's gains come from the head/output mechanism, not from remapping the geometry. |
| `mean_pca` ≫ `x_pca` on P3/P4 for both models | TFM predictions encode biological structure (clusters, direction) that's harder to recover from raw input. |
| `mean_pca` ≈ `x_pca` | The TFM's predictions do not add biologically meaningful structure beyond what's already in the input. Pushes toward Q2's geometry story rather than a representational one. |

## 10. Open items / follow-ups

- **TabICL hidden states**: would require internal-attention hooking; deferred. TabICL has no stable public API for this.
- **CatBoost leaf probes**: mentioned in the interp doc but skipped for now — can reuse existing CatBoost baselines from `presage_final_perturbseq` artifacts.
- **Multi-y TabPFN embeddings**: currently extract only for `y_pca[:, 0]`. Alternative: average embeddings across k refits, one per top-K components. Deferred until headline result is in.
- **CD4 GW extension**: trivial port once pseudobulk result lands.

---

## Changelog

- **2026-04-19**: Plan drafted.
- **2026-04-19**: Script landed — `experiments/scripts/probe_tfm_representations.py` (standalone Hydra entry that reuses `tabicl_multiview.py` data helpers). Launcher `submit_probing_ablation_parallel.sh` mirrors Q2's timeout-SIGKILL pattern.
- **2026-04-19**: Smoke-test iterations on TabPFN/TabICL hepg2 fold 0. Two bugs surfaced and were fixed: (i) `get_embeddings(data_source='train')` returns context-token embeddings in a DIFFERENT vector space than `data_source='test'`; using train-token embeddings for train→test probes gave R² ≈ -13 — fixed by extracting all three splits via `data_source='test'`; (ii) when `_extract_tabpfn_embeddings` was updated to iterate over `("train", "val", "test")` the `main()` call site still passed only val/test, yielding `KeyError: 'train'` in the first parallel submission.
- **2026-04-19**: Full campaign submitted — 30 SLURM array tasks (6 arrays × 5 folds), all COMPLETED in 1–3 min per job under wandb project `tfm_probe_ablation`. No node-exclusion retries needed (submitted with `hydra.launcher.exclude=gpu-h-2` preemptively).
- **2026-04-19**: v1 headline (1-PC hidden_emb, leaky train embedding): hidden_emb appeared to beat x_pca on P2 (Δ = +0.10 to +0.15 R² on top-DE reconstruction). Looked like a clean "TFM builds task-selective rep" result.
- **2026-04-19**: **v1 result rejected after the user flagged single-PC bias.** Switched to K=20 y-PC fits with averaged embeddings (`tfm_probe_ablation_v2`, 1 fold smoke): train→test R² collapsed to **negative** (P1 = −0.79, P2 = −0.12) — worse than the trivial mean baseline. Val→test stayed fine. Diagnosed the failure mode: with TabPFN context = full train set, calling `get_embeddings(x_train, data_source='test')` treats each train row as a query against a context that *contains itself*, causing each embedding to encode its own `y_train_pca[:, k]` via trivial self-attention. Averaging over K=20 y-PCs compounded the leak: train rep ended up encoding `y_train_pca[:, :K]` almost exactly, so Ridge learned an "identity" map that didn't generalize to test.
- **2026-04-19**: **v3 = leak-free K-fold extraction.** For the train split only, embeddings are now extracted via 5-fold CV: each train row is embedded from a TabPFN fit where that row was *not* in the context. Val/test unchanged (held out by construction). Smoke (hepg2 fold 0, 13:59 runtime): train→test P2 = 0.155 — worse than x_pca's 0.222. Confirms the v1 advantage was the leak.
- **2026-04-19**: **Full v3 campaign complete** — 30 jobs, `tfm_probe_ablation_v3`, 8–14 min each. Headline (mean across 5 folds, TabPFN train→test, leak-free):

  | Task | x_pca | hidden_emb | Δ (hepg2 / jurkat / rpe1) |
  |------|------:|-----------:|:-------------------------|
  | P1 y_pca R² | 0.17 / 0.14 / 0.19 | −0.03 / +0.07 / −0.04 | **−0.21 / −0.07 / −0.22** (hidden loses) |
  | P2 top-DE R² | 0.25 / 0.23 / 0.22 | 0.20 / 0.31 / 0.25 | −0.05 / +0.08 / +0.03 (mixed) |
  | P3 phenocopy acc | 0.63 / 0.52 / 0.56 | 0.62 / 0.56 / 0.55 | ≈0 (tied) |
  | P4 DE direction AUROC | 0.69 / 0.74 / 0.70 | 0.74 / 0.75 / 0.75 | +0.05 / +0.01 / +0.05 (hidden slightly wins) |

  Honest interpretation: **TabPFN's hidden embeddings do NOT uniformly make biology more linearly decodable than the raw input features.** They lose on generic subspace recovery (P1, capacity mismatch: 192-d vs 640-d), show dataset-dependent behaviour on P2 (previously looked like +0.13 average, actually roughly a wash), are tied on phenocopy clustering, and show a small consistent edge on DE direction classification. The aggregate story is a **negative Q3 result**: TFMs' perturbation-prediction advantage does **not** come from remapping inputs into a more linearly separable geometry. The advantage must live in the in-context inference step itself, not in a reusable representation.

- **2026-04-19**: TabICL's `mean_pca` rep (val→test) beats `x_pca` decisively on every task (P1 +3.9 R², P2 +4.0 R², P3 +0.11 acc, P4 +0.09 AUROC), but the P1/P2 gap is inflated by a capacity issue on the x_pca side (640-d rep fit on 626 val samples overfits Ridge). The P3/P4 gaps (insensitive to capacity) remain meaningful: the TFM's predictions encode more biologically categorical structure than the input. Caveat: `mean_pca` IS the TFM's prediction, so this is a weak form of the Q3 claim — the prediction encodes the target by definition. The more informative result is the *TabPFN hidden_emb* arm above.
