# Figure 5 — Data Efficiency (pct_train sweep) — Research Log

**Campaign start**: 2026-04-21
**W&B project**: `pct_train_sweep` — <https://czi.wandb.io/gpalla/pct_train_sweep>
**Results directory**: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/pct_train_sweep/`
**Figure**: `paper/figures/pct_train_sweep.{pdf,png}` → Figure 5 (`fig:pct_train_sweep`), appendix
**Plot regen**: `paper/scripts/make_pct_train_sweep.py`
**Submit scripts**: `experiments/scripts/submit_tabpfn_pct_train_sweep.sh`, `experiments/scripts/submit_pct_train_sweep_all.sh`

---

## 1. Objective

Update Figure 5 data-efficiency curves to include **TabPFN** alongside TabICL/CatBoost/PRESAGE, and bring all four models to a consistent, comparable configuration.

## 2. Root cause of the prior inconsistency

Existing TabICL/CatBoost/PRESAGE sweep runs in `pct_train_sweep/` were from **2026-03-22/23** and used a stale config:

- **7 modalities** (incl. `ops_dinov3_phase`) — removed from `top_modalities.yaml` on **2026-04-12** (commit `478aeb7`)
- **`x_pca_n_components: 32`** — current yamls use 64
- `coexpression_source` field did not exist yet (inert in both eras because `use_coexpression_embedding=False` default)

Additionally, the pct=1.0 anchors in Figure 5 came from the `_perturbseq` (Perturb-seq–only) variants in `tabicl-presage-perturb-seq/`, `presage_reproducible_perturbseq/`, `catboost_topmodalities/` — a different modality set from the pct<1.0 sweep (non-perturbseq, multi-modal). So each model's curve had an internal discontinuity at pct=1.0.

## 3. What's been done (2026-04-21 → 2026-04-23)

### Paper changes
- **Moved `context_sweep.pdf` from Figure 1 (main) to Figure 2 (appendix, "Additional Figures")**. `pseudobulk_summary` is now Figure 1 in the main text. In-text reference in `results.tex:11` updated to "Appendix, Figure~\ref{fig:context_sweep}". Rebuild verified.
- **Figure 5 caption updated** to reference "Tabular Foundation Models (TabICL, TabPFN)" instead of TabICL only.

### TabPFN sweep — two iterations
1. **First rerun (x_pca=64, 6 mods)**: 75 jobs → results in `pct_train_sweep_x64_backup/` (moved out of the way).
2. **Second rerun (x_pca=32, 6 mods)**: 75 jobs, currently live in `pct_train_sweep/tabpfn_multiview_*` — confirmed `x_pca_n_components=32` in resolved config. K562 GW gap vs TabICL **persisted** at relMSE ~0.85 (TabPFN) vs ~0.72 (TabICL), ruling out `x_pca` as the cause. The remaining difference is `ops_dinov3_phase` modality (absent for TabPFN, present in the old TabICL runs).

### Plot script (`paper/scripts/make_pct_train_sweep.py`)
- Added `TabPFN` to `MODEL_ORDER`, `FULL_SOURCES`, `SWEEP_JSON_MAP`.
- **All four models now source pct=1.0 anchors from `presage_final/`** (non-perturbseq, multi-modal variants) for internal-consistency of each model's curve.

### Data layout now
- `pct_train_sweep/` — active: TabPFN (x_pca=32, 75 dirs) + soon-to-populate TabICL/CatBoost/PRESAGE reruns (225 dirs).
- `pct_train_sweep_x64_backup/` — 75 old TabPFN x_pca=64 dirs (reversible).
- `pct_train_sweep_old_backup/` — 225 old TabICL/CatBoost/PRESAGE dirs from 2026-03-22/23 (reversible).
- Cellxstate runs (`*_cellxstate,*`) remain untouched in `pct_train_sweep/` (not used by Figure 5).

## 4. Post-rerun observation (2026-04-24)

After the 3-model rerun completed:
- **TabICL and TabPFN curves overlap tightly across all 5 datasets**, including K562 GW. The previous K562 GW gap was entirely explained by the missing `ops_dinov3_phase` modality — not a real TabPFN vs TabICL difference.
- CatBoost is clearly worse than the TFMs on all 4 metrics except K562 GW relMSE, where it's competitive.

### PRESAGE bug + fix (2026-04-24)

First `submit_pct_train_sweep_all.sh` launch silently lost all 5 PRESAGE invocations: Hydra's struct check on `model.pct_train=...` rejected them because PRESAGE's base yaml (`model/transcriptomics/presage/base.yaml`) doesn't declare `pct_train`, unlike the TabICL/TabPFN/CatBoost bases. Error: `Key 'pct_train' is not in struct, full_key: model.pct_train`.

**Fix**: use append syntax `+model.pct_train=0.25,0.5,0.75 +model.pct_train_seed=42` in `experiments/scripts/submit_presage_pct_train_sweep.sh`. Relaunched 2026-04-24 — 75 PRESAGE jobs in flight.

Also updated `paper/scripts/make_pct_train_sweep.py` `SWEEP_JSON_MAP` to accept both `catboost_topmod_*` (current) and `catboost_multiview_*` (legacy) prefixes — the new CatBoost runs use the `_topmod_` prefix in their output dir names.

## 5. IN FLIGHT (as of 2026-04-24)

**3-model rerun (TabICL, CatBoost, PRESAGE)** launched via `submit_pct_train_sweep_all.sh`:

- **Configs**: mirror `presage_final/` exactly (each model's per-dataset yaml in `experiments/configs/`)
  - TabICL: `tabicl_multiview_{ds}.yaml` — x_pca=64, y_pca=128, 6 mods (`top_modalities`), `scale_genes=false`, `concat_modality_features=true`, `n_estimators=16`, `norm_methods=robust`, `feat_shuffle=none`, `outlier_threshold=3.5`
  - CatBoost: `catboost_topmod_{ds-short}.yaml` — x_pca=128, y_pca=128, 6 mods, `scale_genes=true`, default `catboost_params` (iterations=1000, depth=6, l2_leaf_reg=3.0)
  - PRESAGE: `presage_{ds}.yaml` — 40 modalities via PRESAGE's own pathway/embedding pipeline, default transformer hyperparams
- **Overrides**: `launcher=slurm logger.project=pct_train_sweep data.split_id=0,1,2,3,4 model.pct_train=0.25,0.5,0.75 model.pct_train_seed=42`
- **Scope**: 3 models × 5 datasets × 5 folds × 3 pct_train = **225 SLURM jobs**
- **15 SLURM arrays** (one per model × dataset), each `[0-14]`; `array_parallelism=5` per array, so up to ~75 jobs concurrent cluster-permitting.
- **Launched**: 2026-04-23 ~08:50 PT, task ID `bl1n7j3y5`.

## 6. NEXT STEPS (resume here)

1. **Check job completion**:
   ```bash
   squeue -u $USER -h -o "%.12i %.30j %.8T" | grep train
   # or count produced metrics files:
   find /hpc/projects/icd.fast.ops/multpert/gexp_pred_results/pct_train_sweep \
     -maxdepth 3 -name "*test_metrics.json" -newer /tmp/sentinel 2>/dev/null | wc -l
   ```
   Expect 225 new metrics JSONs (plus existing 75 TabPFN).

2. **Regenerate figure**:
   ```bash
   cd paper/scripts && /hpc/mydata/giovanni.palla/venv/py312/bin/python make_pct_train_sweep.py
   ```
   Inspect `paper/figures/pct_train_sweep.png` — TabPFN and TabICL curves should now track closely on all 5 datasets (the `ops_dinov3_phase` mismatch will be gone).

3. **If K562 GW gap still remains after rerun**: it's a genuine TabPFN-vs-TabICL difference on that dataset, not a config artifact. Note it in the paper.

4. **Rebuild manuscript**:
   ```bash
   cd paper && pdflatex -interaction=nonstopmode manuscript.tex && pdflatex manuscript.tex
   ```

5. **Clean up** (only once satisfied with results): `rm -rf pct_train_sweep_x64_backup/ pct_train_sweep_old_backup/`.

## 7. Open questions

- Does matching today's `top_modalities` (6 mods) actually hurt TabICL on K562 GW compared to the old 7-mod runs? If yes, we may want to revisit the decision to drop `ops_dinov3_phase` — or add it back as a dataset-specific override for K562 GW.
