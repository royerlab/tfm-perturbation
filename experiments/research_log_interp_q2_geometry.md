# Interp Q2 — Output-Space Geometry for TabPFN & TabICL — Research Log

**Campaign start**: 2026-04-17
**W&B project** (proposed): `tfm_decomp_ablation`
**PCA baseline** (reused, not rerun): `presage_final_perturbseq`

**Results directory**: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/tfm_decomp_ablation/`
**Linked doc**: [`interp_experiments.md`](interp_experiments.md) — tackles **Q2** (PCA geometry)
**Replaces**: `paper/figures/decomposition_comparison.pdf` (Appendix, current "PCA vs ICA vs NMF+ICA" bar chart at `appendix.tex:302` — the existing 3-method comparison whose result is already known from autoresearch v4).

---

## 1. Objective

Test *which* property of the output PCA supports in-context inference, given that the pseudobulk pipeline regresses each `y_decomposition` component independently (`tabicl_multiview.py:1737–1746`).

### What per-axis regression rules in / out

Each of `d_y=128` components is fit independently with per-target normalization (`norm_methods=robust`). Consequences:

- **Column order is invariant** — any permutation of components gives identical predictions. → Variance-sort, component reordering, etc. are non-manipulations.
- **Per-column scale is ~invariant** — TabICL/TabPFN normalize each target internally. → Whitening is near-no-op.
- **Orthonormal change-of-basis on the output is approximately invariant via Parseval** — if components are orthonormal, total gene-space error equals total target-space error under any rotation. Can still move nonlinearly (TabICL is not linear in y), but not through a variance-concentration mechanism.

The manipulations that *can* change the prediction error are therefore:

1. **Which subspace** the G-dim treatment-effect vector is projected into.
2. **Non-orthogonality of the basis** — breaks Parseval; some axes get disproportionate weight at inverse-transform time.
3. **Per-axis marginal distribution** within a fixed subspace — TabICL is nonlinear in y, so rotating to different marginals (Gaussian-like for PCA, heavy-tailed/independent for ICA) can shift per-axis predictability.

## 2. Scope

### Models (2)
- `TabPFN` — `tabpfn_multiview_*_perturbseq`
- `TabICL` — `tabicl_multiview_*_perturbseq`

### Datasets (3)
- `nadig_hepg2`
- `nadig_jurkat`
- `replogle_rpe1_essential_unfiltered`

Same as Q1 (support-set ablation).

### Folds (5)
`data.split_id = 0,1,2,3,4`.

### Where we intervene
**Output-space decomposition only** (`y_decomposition`, `d_y=128`). `x_decomposition=pca` held fixed across all conditions.

## 3. Conditions

| ID | `y_decomposition` | Subspace | Basis | What it tests |
|----|-------------------|----------|-------|---------------|
| Q0 | `pca` *(reuse baseline)* | top-128 variance | orthonormal, variance-ordered | — |
| Q1 | `pca_tail` | **bottom-128 variance** | orthonormal | is the top-variance subspace where the signal lives? |
| Q2 | `gaussian_projection` | **random** (iid Gaussian, `d_y=128`) | near-orthonormal | does *any* 128-d subspace work, or does PCA's subspace matter? |
| Q3 | `pca_random_rot` | top-128 (same as Q0) | random orthogonal rotation of PCA basis | is TabICL/TabPFN rotation-invariant on outputs? (tests linearity-in-y) |
| Q4 | `ica` | top-128 (PCA-whitened → rotated) | orthogonal, independence-maximizing | does a principled non-random rotation within the PCA subspace change per-axis predictability? |
| Q5 | `nmf` | different (non-negative factorization, `d_y=128`) | non-orthogonal, non-negative | joint test: breaks Parseval *and* changes subspace; replaces the old figure's result on corrected data |

**Runs per condition**: 2 models × 3 datasets × 5 folds = **30**.
**New runs**: 5 new × 30 = **150**. Q0 reused from `presage_final_perturbseq`.

### 3.1 How each condition is produced

All interventions preserve the `fit_transform → per-component regression → inverse_transform` contract and the variance-propagation helper `_reconstruction_components` at `tabicl_multiview.py:118`.

- **`pca_tail`** — fit `PCA(n_components=n_train − 1)` (or the max available), keep the last 128 components. Same-rank, opposite end of the variance spectrum. Orthonormal basis → Parseval holds.
- **`gaussian_projection`** — `sklearn.random_projection.GaussianRandomProjection(n_components=128, random_state=seed)`. Rows are near-orthonormal asymptotically; for exact Parseval, apply a QR re-orthogonalization post-fit. Different subspace, no signal bias.
- **`pca_random_rot`** — fit `PCA(n_components=128)`, draw orthogonal `R ∈ R^{128×128}` via `scipy.stats.ortho_group.rvs(seed)`, wrap: `transform(X) = PCA.transform(X) @ R`; `components_ ← R.T @ PCA.components_`; `inverse_transform(Z) = Z @ components_ + mean`. Same subspace, same Parseval, different axes.
- **`ica`** — existing path (`FastICA(n_components=128, whiten='unit-variance', random_state=42)`). sklearn whitens with PCA first, so the subspace is the top-128 PCA subspace; the rotation is chosen to maximize per-axis non-Gaussianity.
- **`nmf`** — existing path (`NMF(n_components=128, init='nndsvda', random_state=42)`), target shifted to non-negative per-feature (`_shift_nonneg`, `tabicl_multiview.py:112`). Non-orthogonal `components_`; Parseval does *not* hold.

`geometry_seed` controls the rotation / projection sampling; fixed across folds (fold variance = data variance, matching Q1 convention).

## 4. Implementation plan

### 4.1 Extend the decomposition factory

In `src/ops_multi_modal/models/transcriptomics/tabicl_multiview.py`:

```python
_VALID_DECOMPOSITIONS = {
    "pca", "ica", "nmf", "none",
    "pca_tail", "pca_random_rot", "gaussian_projection",
}
```

Extend `_make_decomposition` (`tabicl_multiview.py:81`) to dispatch the three new options to small wrapper classes that each expose `fit_transform`, `transform`, `inverse_transform`, and a `.components_` attribute (so `_reconstruction_components` at `tabicl_multiview.py:118` works unchanged). Estimated ~60 LOC total.

### 4.2 Expose seed

Add to `model/transcriptomics/{tabicl,tabpfn}_multiview_base.yaml`:
```yaml
geometry_seed: 42
```

Consumed by `pca_random_rot` and `gaussian_projection`; ignored otherwise.

### 4.3 Smoke-test round-trip residuals on one fold

For each new option, after `fit_transform` on `y_train_scaled`, assert the round-trip residual `||Y − inverse_transform(transform(Y))||_F` is:
- **Q3 (`pca_random_rot`)**: equal to plain PCA residual (orthogonal rotation preserves reconstruction).
- **Q1 (`pca_tail`)**: much larger (expected — we're keeping noise components).
- **Q2 (`gaussian_projection`)**: close to but above plain PCA (random subspace misses some signal).

Smoke command per option:
```bash
python experiments/scripts/train.py --config-name tabicl_multiview_nadig_hepg2_perturbseq \
  data.split_id=0 \
  +model.y_decomposition=<OPT> \
  +model.geometry_seed=42 \
  logger.project=tfm_decomp_smoke
```

## 5. Launch

Per-job runtime: ~30–60 min (same as Q1 — the per-component loop is identical, only the fit of the decomposition differs).

Launcher: [`scripts/submit_geometry_ablation_parallel.sh`](scripts/submit_geometry_ablation_parallel.sh) — mirror of `submit_supportset_ablation_parallel.sh` with the `timeout 600 SIGKILL` wrapper to avoid Hydra's submitit blocking across ~150 jobs.

### 5.1 Exact CLI

One multirun invocation per config:
```bash
python experiments/scripts/train.py \
  --config-name <CFG> --multirun \
  launcher=slurm \
  logger.project=tfm_decomp_ablation \
  data.split_id=0,1,2,3,4 \
  model.y_decomposition=pca_tail,gaussian_projection,pca_random_rot,ica,nmf \
  model.geometry_seed=42
```

`<CFG>` iterates over the same six configs as Q1:
- `tabpfn_multiview_nadig_hepg2_perturbseq`
- `tabpfn_multiview_nadig_jurkat_perturbseq`
- `tabpfn_multiview_replogle_rpe1_essential_unfiltered_perturbseq`
- `tabicl_multiview_nadig_hepg2_perturbseq`
- `tabicl_multiview_nadig_jurkat_perturbseq`
- `tabicl_multiview_replogle_rpe1_essential_unfiltered_perturbseq`

Per config: 5 conditions × 5 folds = 25 SLURM array jobs. 6 configs × 25 = **150 new SLURM jobs total**.

W&B run grouping: `(model, dataset, y_decomposition)` via run names + config logging.

## 6. Readouts

Same primary metrics as Q1 (from PRESAGE evaluator, already logged):
- `relMSE_top20_de`
- `cosine_similarity`
- `phenocopy_auroc`
- `recall@10`

Per-run payload additionally logs the train `inverse_transform` round-trip residual per modality — sanity check that each decomposition is behaving as expected.

## 7. Analysis plan

1. **Headline figure (replaces `fig:decomposition`)**: single-panel or two-panel barplot, one bar per `y_decomposition`, grouped by dataset, faceted by model. Metric = cosine similarity (top-20 DE), aggregated across folds with SEM. PCA baseline shown as a horizontal reference line or leftmost bar.
2. **Property attribution** (narrative): map each observed Δ to the corresponding isolation:
   - Q0 vs Q1 → subspace (top vs tail variance)
   - Q0 vs Q2 → subspace (top variance vs random)
   - Q0 vs Q3 → rotation-invariance within the top subspace
   - Q0 vs Q4 → principled rotation (independence) within the top subspace
   - Q0 vs Q5 → non-orthogonal basis + subspace shift (joint; old-figure reproduction)
3. **Connection to `fig:pca_sweep`**: if Q2 (random projection) is close to Q0, it reinforces the saturation story — 128 dims is enough regardless of which 128. If Q2 is much worse, the top-variance subspace is doing real work.

## 8. Expected outcomes & their interpretations

| Observation | Interpretation |
|---|---|
| Q1 (tail-PCA) catastrophic, Q2 (random proj) close to Q0 | The top-variance subspace *contains* the signal but PCA's specific top-k choice is not uniquely required; any "signal-carrying" dim-budget suffices. Strongest support for a "low-rank signal, rank is what matters" story. |
| Q1 and Q2 both catastrophic | PCA's top-variance subspace is specifically what matters; random dim reduction loses signal. Supports the manuscript's PCA-is-key claim. |
| Q3 (random rot) ≈ Q0 and Q4 (ICA) ≈ Q0 | TabPFN/TabICL are approximately rotation-invariant on targets within the top subspace. Combined with a Q1 drop, this localizes the mechanism to "correct subspace, basis-agnostic." |
| Q3 ≈ Q0 but Q4 ≠ Q0 | Rotation-invariant to *random* rotations but sensitive to the particular marginal-shape structure ICA imposes. Interesting: per-axis distribution shape matters beyond variance. |
| Q5 (NMF) worst of all | Reproduces the v4 result on clean data; confirms the old figure's conclusion while the Q1–Q4 axis tells a richer mechanistic story. |
| Q5 close to Q0 | Would contradict the v4 memory — rerun first to sanity-check before believing. |

## 9. Open items / follow-ups

- **Input-side (`x_decomposition`)**: deferred. The multimodal feature side has its own preprocessing; isolating Q2 is cleanest on the output side.
- **Sparse / varimax-rotated PCA**: deferred. Only worth running as a fourth rotation-variant if Q3 ≠ Q0 (i.e., if within-subspace rotation does something).
- **CD4 GW extension**: trivial port once the pseudobulk result lands (same knobs work with `tabicl_multiview_cd4_gw_d{1,2}_perturbseq.yaml`).
- **What does NOT need testing** (per-axis regression makes these no-ops): component reordering, per-axis rescaling / whitening, ICA vs ICA-with-sorted-axes.

---

## Changelog

- **2026-04-17**: Plan drafted; initial "break PCA / fix NMF" framing discarded after recognizing that column order, per-axis scale, and orthogonal rotation of already-orthogonal bases are all approximate no-ops under per-axis independent regression with internal target normalization.
- **2026-04-17**: Code landed — `_PCATail`, `_PCARandomRot`, `_GaussianProjection` wrappers + `geometry_seed` kwarg in `tabicl_multiview.py` (inherited by `TabPFNMultiviewModel`); `geometry_seed: 42` exposed in both TabICL/TabPFN base YAMLs. Unit smoke passed (round-trip residuals: `pca_random_rot` matches PCA; `pca_tail` and `gaussian_projection` large, as expected). End-to-end SLURM smoke on `tabicl_multiview_nadig_hepg2_perturbseq` split_id=0 (array 31102948) — 3 jobs × ~4 min, all COMPLETED; TabICL `cosine_top20_de` on test: `pca_random_rot`=0.473 (≈ PCA baseline, Parseval + rotation-invariance), `pca_tail`=0.008, `gaussian_projection`=0.131 (both subspace-breakers catastrophic).
- **2026-04-17**: Full campaign submitted — 150 SLURM jobs across 6 arrays (31108095–31108100), one per `(model, dataset)` config, each 5 decompositions × 5 folds = 25 tasks with `%5` throttle. Single wandb project `tfm_decomp_ablation`. Submitted via `scripts/submit_geometry_ablation_parallel.sh` (same `timeout 600 SIGKILL` pattern as the Q1 parallel launcher).
- **2026-04-17**: Of the 150, 102 COMPLETED and 48 FAILED with a spurious `hydra.errors.MissingConfigException: Cannot find primary config '<cfg_name>'` — not a real config issue (the configs load cleanly interactively and on other nodes). All 48 failures were tasks that SLURM scheduled onto **gpu-h-2**; tasks of the same arrays that landed on other nodes (gpu-h-5, gpu-g-2, gpu-h-1) succeeded. Concretely, the 48 failures were tasks 9–24 of the three TabPFN arrays (31108095, 31108096, 31108099): (split_id=1, y=nmf) + (split_id∈{2,3,4} × 5 decompositions). Re-submitted via `scripts/submit_geometry_ablation_retry.sh` — 6 Hydra multiruns (1-job `split=1×nmf` + 15-job `splits=2,3,4 × all 5 decomps` per TabPFN config), total 48 new jobs (arrays 31110576–31110581), with `hydra.launcher.exclude=gpu-h-2` to avoid the bad node.
- **2026-04-24**: Follow-up — added `ica_fullrank` (`_ICAFullRank` in `tabicl_multiview.py`). Motivation: the existing `ica` row is FastICA *within the top-128 PCA subspace* because sklearn's unit-variance whitening PCA-reduces to `n_components` before rotating (see `geometry_ablation.tex` caption). `ica_fullrank` fits FastICA at the max feasible rank (`min(n_train−1, n_features)`) and selects the 128 sources with largest |excess kurtosis|, so the basis genuinely leaves the top-128 PCA subspace. `components_`/`mixing_`/`mean_` still conform to the sklearn PCA contract consumed by `_reconstruction_components`. Unit smoke passed (round-trip: at n_components=max_rank the reconstruction is ~numerically exact; at n_components=128 it is large, as expected because we sacrifice the top-variance subspace).
- **2026-04-24**: End-to-end SLURM smoke on `tabicl_multiview_nadig_hepg2_perturbseq` split_id=0 (job 31400948) COMPLETED in 9m39s. TabICL `paper_cosine_top20_de` on test = 0.169 — between `gaussian_projection` (0.120) and the in-subspace `ica` (0.443), as predicted: leaving the top-128 PCA subspace crashes performance toward the random-projection baseline, even with a principled (kurtosis-maximising) rotation. Strengthens the "top-variance subspace is what matters, basis within it is approximately free" reading of the existing ablation.
- **2026-04-24**: Full follow-up campaign submitted — 30 SLURM jobs across 6 arrays (31401219–31401224), one per `(model, dataset)` config, 5 folds × 1 decomposition (`y_decomposition=ica_fullrank`) with `%5` throttle. Project `tfm_decomp_ablation`. Launcher: `scripts/submit_geometry_ablation_ica_fullrank.sh` (same `timeout 600 SIGKILL` pattern).
- **2026-04-24**: Campaign cancelled on realisation that the original `ica` row is correctly labelled in `geometry_ablation.tex` ("FastICA on the same top-128 PCA subspace") and `ica_fullrank` is a *new* question (does ICA's non-Gaussianity criterion pick a good alternative subspace?), not a correction. Whether to add it as a 7th column is a paper-level decision. `scancel 31401219..31401224` killed 26 still-running/pending tasks; **preserved**: smoke 31400948 (TabICL HepG2 split 0, `cosine_top20_de=0.169`) and 4 completed tasks in array 31401219 = TabICL Jurkat splits 0–3 (artifacts at `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/tfm_decomp_ablation/2026-04-24/13-14-20/{0..3}/`).
