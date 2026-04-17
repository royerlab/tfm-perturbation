# Interp Q1 — Support-Set Ablation for TabPFN & TabICL — Research Log

**Campaign start**: 2026-04-16
**W&B projects**:
- Random arm: `tfm_supportset_random` — <https://czi.wandb.io/gpalla/tfm_supportset_random>
- FPS arm: `tfm_supportset_fps` — <https://czi.wandb.io/gpalla/tfm_supportset_fps>
- 100% baseline (reused, not rerun): `presage_final_perturbseq` — <https://czi.wandb.io/gpalla/presage_final_perturbseq>

**Results directory**: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/{tfm_supportset_random,tfm_supportset_fps}/`
**Linked doc**: [`interp_experiments.md`](interp_experiments.md) — tackles **Q1 / Experiment 1** (context relevance / support-set ablation)

---

## 1. Objective

Test whether TFM (TabPFN / TabICL) performance on perturbation prediction is driven by:
- **H1 (size)**: the *quantity* of in-context training perturbations, regardless of which ones; or
- **H2 (composition)**: the *choice* of training perturbations — specifically, their coverage of the perturbation response manifold.

The FPS arm (H2) is the key contrast: if a maximally diverse subset beats a random subset at matched size, the TFM is exploiting support-set structure, not just count.

## 2. Scope

### Models (2)
- `TabPFN` — `tabpfn_multiview_*_perturbseq`
- `TabICL` — `tabicl_multiview_*_perturbseq`

### Datasets (3)
- `nadig_hepg2`
- `nadig_jurkat`
- `replogle_rpe1_essential_unfiltered`

K562 is excluded (runtime cost). All 3 use the `_perturbseq` config variant (top modalities + held-out Perturb-seq pseudobulk), matching the existing 100% baseline sweep.

### Folds (5)
`data.split_id = 0,1,2,3,4` — splits are pre-defined, so fold is the only source of variance in the sweep.

### Runs per condition
2 × 3 × 5 = **30**.

## 3. Conditions

| ID | Strategy | `pct_train` | Runs | Notes |
|----|----------|-------------|------|-------|
| A  | full training set | 1.00 | — | **Reuse existing baseline** from `presage_final_perturbseq` |
| B25 | random subsample | 0.25 | 30 | seed=42 |
| B50 | random subsample | 0.50 | 30 | seed=42 |
| B75 | random subsample | 0.75 | 30 | seed=42 |
| C25 | FPS on pseudobulk-effect vectors | 0.25 | 30 | deterministic |
| C50 | FPS on pseudobulk-effect vectors | 0.50 | 30 | deterministic |
| C75 | FPS on pseudobulk-effect vectors | 0.75 | 30 | deterministic |

**Total new runs**: 6 × 30 = **180**.
**Seeds for random**: 1 seed per pct (folds provide the variance budget).

## 4. Structured selection: farthest-point sampling (FPS)

### Rationale

FPS maximizes coverage of the train-set response manifold. Contrasted with random (density-weighted sampling), it isolates the effect of *composition* from *size*:

- FPS ≫ random at matched pct → TFM exploits support-set diversity.
- FPS ≈ random → size dominates; composition is second-order.
- FPS < random → density (redundancy near common pathways) helps.

Chosen over alternatives because:
- **Fixed global subset** (not per-query) → reuses the existing `train_labels` pathway at `tabicl_multiview.py:1463`, no change to the fit/predict loop.
- **Uses features already computed** (pseudobulk − control mean per perturbation) → no new embeddings to load.
- **Prior-agnostic** → does not leak ESM / BioGPT / pathway-embedding choice into the result.

### Algorithm

For a given fold's `train_labels` and target count `n_keep = round(pct_train * |train_labels|)`:

1. For each `p ∈ train_labels`, compute effect vector
   `e_p = mean(gene_matrix[p]) − mean(gene_matrix[control_label])` across genes
   (or reuse the already-built logFC pseudobulk for the perturbation).
2. PCA-reduce `{e_p}` to 16 dims, scale.
3. Greedy farthest-point sampling in PCA-reduced space:
   - Seed with the perturbation whose effect vector has the largest L2 norm (strongest effect).
   - Iteratively add `argmax_p min_{q ∈ S} ||e_p − e_q||_2` until `|S| = n_keep`.
4. Return the sorted label list.

Deterministic given fold + pct_train, so no seed needed. Result is cached per `(dataset, fold, pct_train)` at `/hpc/projects/icd.fast.ops/multpert/presage/cache/fps_selections/` to avoid recomputation across TabPFN/TabICL runs.

## 5. Implementation plan

### 5.1 Expose `pct_train` knobs in YAML

Add to both base configs (they do not need to be in the dataset-specific configs):

- `experiments/configs/model/transcriptomics/tabicl_multiview_base.yaml`
- `experiments/configs/model/transcriptomics/tabpfn_multiview_base.yaml`

```yaml
pct_train: 1.0
pct_train_seed: 42
train_selection: random   # random | fps_effect
```

### 5.2 Add `train_selection` arg + FPS selector to `TabICLMultiviewModel`

File: `src/ops_multi_modal/models/transcriptomics/tabicl_multiview.py`

- Add `train_selection: str = "random"` to `__init__` (near line 1164), validate against `{"random", "fps_effect"}`, assign to `self.train_selection`.
- Replace the subsampling block at lines 1463–1474 with:
  ```python
  if self.pct_train < 1.0:
      n_keep = max(1, int(len(train_labels) * self.pct_train))
      if self.train_selection == "fps_effect":
          train_labels = self._fps_select(
              train_labels, feature_map, gene_matrix, gene_index, n_keep
          )
      else:  # random
          rng = np.random.RandomState(self.pct_train_seed)
          train_labels = sorted(rng.choice(train_labels, size=n_keep, replace=False))
      log.info(
          "[TabICL][%s] pct_train=%.2f (%s): %d -> %d train perturbations",
          modality_name, self.pct_train, self.train_selection,
          len(split_labels["train"]), len(train_labels),
      )
  ```
- Implement `_fps_select` as a private method (~30 LOC) per §4. Control label is excluded from the FPS candidate pool and retained verbatim in the output.
- Cache FPS selections keyed by `(dataset, fold_id, pct_train)` under `/hpc/projects/icd.fast.ops/multpert/presage/cache/fps_selections/<dataset>_fold<k>_pct<p>.json`.

TabPFN inherits all of this for free (`TabPFNMultiviewModel` extends `TabICLMultiviewModel`).

### 5.3 Verify on one fold before full launch

```bash
python experiments/scripts/train.py --config-name tabpfn_multiview_nadig_hepg2_perturbseq \
  data.split_id=0 \
  +model.pct_train=0.25 \
  +model.train_selection=fps_effect \
  logger.project=tfm_supportset_smoke
```

Check: log line confirms `fps_effect` path, cached selection file lands on disk, run finishes with expected PRESAGE metrics.

## 6. Launch

Expected per-job runtime: ~30–60 min (sub-linear in `pct_train`, since TabPFN inference scales with support-set size).

Launcher script: [`scripts/submit_supportset_ablation.sh`](scripts/submit_supportset_ablation.sh) — takes `random`, `fps`, or `both` as argument.

### 6.1 Exact CLI used (no new dataset-level configs; all via base-YAML overrides)

Per config (repeated for each of the 6 in `CONFIGS`), two multirun invocations — one per arm. Each multirun submits 3 pcts × 5 folds = 15 SLURM array jobs via `launcher=slurm`.

**Random arm** (wandb project: `tfm_supportset_random`):
```bash
python experiments/scripts/train.py \
  --config-name <CFG> --multirun \
  launcher=slurm \
  logger.project=tfm_supportset_random \
  data.split_id=0,1,2,3,4 \
  model.pct_train=0.25,0.5,0.75 \
  model.pct_train_seed=42 \
  model.train_selection=random
```

**FPS arm** (wandb project: `tfm_supportset_fps`):
```bash
python experiments/scripts/train.py \
  --config-name <CFG> --multirun \
  launcher=slurm \
  logger.project=tfm_supportset_fps \
  data.split_id=0,1,2,3,4 \
  model.pct_train=0.25,0.5,0.75 \
  model.train_selection=fps_effect
```

Where `<CFG>` iterates over:
- `tabpfn_multiview_nadig_hepg2_perturbseq`
- `tabpfn_multiview_nadig_jurkat_perturbseq`
- `tabpfn_multiview_replogle_rpe1_essential_unfiltered_perturbseq`
- `tabicl_multiview_nadig_hepg2_perturbseq`
- `tabicl_multiview_nadig_jurkat_perturbseq`
- `tabicl_multiview_replogle_rpe1_essential_unfiltered_perturbseq`

### 6.2 One-shot submission

```bash
bash experiments/scripts/submit_supportset_ablation.sh both
```

No new Hydra configs were created. The three ablation knobs (`pct_train`, `pct_train_seed`, `train_selection`) were added to both `model/transcriptomics/tabicl_multiview_base.yaml` and `model/transcriptomics/tabpfn_multiview_base.yaml`, so all dataset-level configs inherit them and CLI overrides use plain `model.X=Y` (no `+` prefix).

W&B runs are grouped by `(model, dataset, pct_train, train_selection)` for analysis via run names + config logging.

## 7. Readouts

Primary metrics (from PRESAGE evaluator, already logged):

- `relMSE_top20_de`
- `cosine_similarity`
- `phenocopy_auroc`
- `recall@10`

Per-run payload also stores `n_train_perts` per modality (log line at `tabicl_multiview.py:1468–1473`), so the actual used count is recoverable.

## 8. Analysis plan

1. **Degradation curves**: for each (model, dataset, metric), plot metric vs. `pct_train ∈ {0.25, 0.5, 0.75, 1.0}` with two lines (random, FPS), error bands across folds. One figure, 3 datasets × 2 models = 6 panels, 4 metrics stacked.
2. **Composition gap**: for each (model, dataset, pct, fold) compute `Δ = FPS_metric − random_metric`. Report bootstrapped mean ± 95% CI across folds. This is the headline number for H2.
3. **Saturation**: compare FPS @ 25% / 50% / 75% to full-context 100%. If FPS @ 25% ≈ 100%, TFMs are support-set-redundant in the current regime.
4. **Per-dataset breakdown**: the 3 datasets differ in `n_train` (rpe1 > hepg2 ≈ jurkat) — expect the FPS advantage to shrink as `n_train` grows, since random already covers the manifold densely.

## 9. Expected outcomes & their interpretations

| Observation | Interpretation |
|---|---|
| FPS ≫ random at 25%, gap closes at 75% | TFMs exploit diversity; random wastes budget on redundant near-duplicates. Supports H2. |
| FPS ≈ random at all pcts | Size dominates, composition second-order. Pushes next experiment toward per-query retrieval (interp doc Q1 alt strategies). |
| FPS < random at some pcts | Density of common pathways is informative; FPS over-weights outlier perturbations. Useful negative result. |
| FPS @ 25% already matches 100% baseline | Current baselines are in the saturating regime — diminishing returns from more context. Has implications for the CD4 GW scaling story. |

## 10. Open items / follow-ups

- **Per-query nearest-neighbor support sets** (interp doc Q1, bullets "nearest / farthest / pathway-matched") — deferred. Requires restructuring the fit loop so the support set changes per test perturbation; out of scope for this first experiment.
- **Pathway / gene-family-matched subsets** — requires a biological grouping that is consistent across all 3 cell lines; worth a separate pass once the geometry result is in.
- **Extension to CD4 GW** — once the pseudobulk benchmarks are characterized, the same knobs trivially port to the CD4 GW configs (they already use `tabicl_multiview_cd4_gw_d{1,2}_perturbseq.yaml`).

---

## Changelog

- **2026-04-16**: Plan drafted.
- **2026-04-16**: Code landed — `_VALID_TRAIN_SELECTIONS`, `train_selection` kwarg, and `_fps_select` method in `tabicl_multiview.py`; `pct_train`/`pct_train_seed`/`train_selection` exposed in both TabICL/TabPFN base YAMLs. Smoke test (import + instantiation + FPS determinism on synthetic data) passed.
- **2026-04-16**: Submitted 180 SLURM jobs total, split across `tfm_supportset_random` and `tfm_supportset_fps` wandb projects. First config × random arm submitted serially via `scripts/submit_supportset_ablation.sh` (SLURM array 31028368). Remaining 11 multiruns submitted in parallel via `scripts/submit_supportset_ablation_parallel.sh` (arrays 31028423–31028435) — parallel script needed because Hydra's submitit launcher blocks on SLURM array completion by default, which would have serialized submission across ~24h; workaround wraps each Python call in `timeout 600 SIGKILL` so Python exits after sbatch submission rather than polling to completion (the SLURM arrays persist beyond the caller).
