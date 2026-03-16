---
name: autoresearch
description: Autonomous experiment loop for ops_multi_modal. Proposes, runs, evaluates, and iterates on ML experiments using Hydra configs. Use when asked to run autonomous research experiments.
argument-hint: <config-name> [hydra overrides...]
disable-model-invocation: true
---

# autoresearch — Autonomous Experiment Loop

This skill runs an autonomous research loop, adapted from [Karpathy's autoresearch](https://github.com/karpathy/autoresearch), for the `ops_multi_modal` benchmark. You propose changes, run experiments, evaluate results, and iterate — indefinitely until manually stopped.

Arguments: $ARGUMENTS

## Folder Organization

All autoresearch outputs live under `autoresearch/` at the repo root, organized by campaign:

```
autoresearch/
├── plot_autoresearch.py              # Shared plotting script
├── nadig_jurkat/                     # Single-dataset campaign
│   ├── RESEARCH_TABICL_FROZEN.md
│   ├── RESEARCH_TABICL_FROZEN_NADIG_JURKAT.md
│   ├── autoresearch_results.tsv
│   └── *.pdf, *.png                  # Plots
├── multi_dataset/                    # Cross-dataset validation campaign
│   ├── RESEARCH_TABICL_FROZEN_MULTI_DATASET.md
│   ├── multi_dataset_autoresearch_results.tsv
│   └── *.pdf, *.png
├── k562_diagnostic/                  # Failure mode diagnostic
│   ├── RESEARCH_K562_DIAGNOSTIC.md
│   ├── k562_diagnostic_results.tsv
│   └── k562_diagnostic_phase*.tsv
└── <new_campaign>/                   # Future campaigns follow same pattern
    ├── RESEARCH_<CAMPAIGN>.md
    ├── <campaign>_results.tsv
    └── *.pdf, *.png
```

Each campaign folder contains:
- **`RESEARCH_*.md`** — Interpretive log with findings, tables, and conclusions
- **`*_results.tsv`** — Machine-readable experiment results (TSV, not CSV)
- **Plots** (PDF/PNG) — Visualizations of results

## Setup

1. **Parse arguments**: The first token of `$ARGUMENTS` is `<config-name>` (e.g. `presage_cellxstate`). Remaining tokens are Hydra overrides (e.g. `modality=dinov3_phase data.split_id=0`). If no `data.split_id` override is provided, default to `data.split_id=0` for fast single-fold iteration.

2. **Create the branch**: `git checkout -b autoresearch/<config-name>-$(date +%Y%m%d)` from the current branch. The branch must not already exist.

3. **Create the campaign folder**: `mkdir -p autoresearch/<campaign-name>/` where `<campaign-name>` is a short descriptive slug (e.g. `nadig_jurkat`, `multi_dataset`, `k562_diagnostic`).

4. **Read the in-scope files** for full context:
   - `experiments/configs/<config-name>.yaml` — the top-level experiment config.
   - Follow its `defaults` list to read the model config group (e.g. `experiments/configs/model/transcriptomics/presage/base.yaml`).
   - Follow the model config's `_target_` to read the model Python source (e.g. `src/ops_multi_modal/models/transcriptomics/presage.py`).
   - `experiments/scripts/train.py` — the training entry point.
   - `.claude/LEARNINGS.md` — critical project-specific knowledge.

5. **Initialize `autoresearch/<campaign>/results.tsv`** with the header row:
   ```
   id	commit	val_mse_top20	val_cos_top20	status	description	code_changes
   ```

6. **Run baseline**: Execute the experiment as-is to establish the starting metrics. Log as experiment 0 with status `baseline`.

7. **Confirm and go**: Print the baseline results and begin the experiment loop.

## Running Experiments

Each experiment runs locally on the current node. Launch with:

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name <config-name> <hydra-overrides> > run.log 2>&1
```

Redirect ALL output to `run.log` — do NOT use tee or let output flood your context window.

## Parsing Results

### Finding the output directory

The training script logs: `Output directory: <path>`. Extract it from `run.log`:

```bash
grep "Output directory:" run.log | tail -1 | sed 's/.*Output directory: //'
```

### Metrics JSON files

The metrics file name depends on the model family (determined by `<config-name>` prefix):

| Config prefix | Metrics file |
|---------------|-------------|
| `presage` | `<output_dir>/logs/presage_val_metrics.json` |
| `tabicl_multiview` | `<output_dir>/logs/tabicl_multiview_val_metrics.json` |
| `tabicl_finetuned` | `<output_dir>/logs/tabicl_finetuned_val_metrics.json` |
| `catboost_multiview` | `<output_dir>/logs/catboost_multiview_val_metrics.json` |

Test metrics use the same pattern with `_test_metrics.json`.

### JSON structure

```json
{
  "summary": {
    "paper_relative_mse_top20_de": 0.85,
    "paper_cosine_top20_de": 0.62,
    "paper_relative_mse_top200_de": ...,
    "paper_cosine_top200_de": ...,
    ...
  },
  "raw": { ... }
}
```

**Primary metric**: `summary.paper_relative_mse_top20_de` — **lower is better**.
**Secondary metric**: `summary.paper_cosine_top20_de` — **higher is better**.

Extract with:

```bash
python3 -c "import json; d=json.load(open('<output_dir>/logs/<prefix>_val_metrics.json')); print(f'val_mse_top20={d[\"summary\"][\"paper_relative_mse_top20_de\"]:.6f}'); print(f'val_cos_top20={d[\"summary\"][\"paper_cosine_top20_de\"]:.6f}')"
```

If the JSON file does not exist, the run crashed. Run `tail -50 run.log` to read the stack trace.

## Results TSV

Log every experiment to `autoresearch/<campaign>/results.tsv` (tab-separated, NOT comma-separated).

Columns:

```
id	commit	val_mse_top20	val_cos_top20	status	description	code_changes
```

1. `id` — sequential integer starting at 0
2. `commit` — short git hash (7 chars)
3. `val_mse_top20` — `paper_relative_mse_top20_de` value (6 decimal places). Use `0.000000` for crashes.
4. `val_cos_top20` — `paper_cosine_top20_de` value (6 decimal places). Use `0.000000` for crashes.
5. `status` — one of: `baseline`, `keep`, `discard`, `crash`
6. `description` — short text of what was tried
7. `code_changes` — one of: `none`, `config`, `model code`, `config+model`

Example:

```
id	commit	val_mse_top20	val_cos_top20	status	description	code_changes
0	a1b2c3d	0.850000	0.620000	baseline	baseline run	none
1	b2c3d4e	0.830000	0.640000	keep	increase hidden dim to 256	config
2	c3d4e5f	0.860000	0.610000	discard	switch to GeLU activation	model code
3	d4e5f6g	0.000000	0.000000	crash	double model width (OOM)	config
```

## The Experiment Loop

LOOP FOREVER:

1. **Review state**: Read `autoresearch/<campaign>/results.tsv` to see what has been tried and what the current best is. Read the current model code/configs to identify opportunities.

2. **Propose**: Come up with ONE specific, atomic experimental idea. Each experiment tests exactly one hypothesis. State it clearly in one sentence before implementing.

3. **Implement**: Make the change — either a config edit (YAML or Hydra override) or a code edit (model source). Git add and commit with message: `autoresearch: #<id> - <description>`.

4. **Run**: Execute the experiment:
   ```bash
   /hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
     --config-name <config-name> <hydra-overrides> > run.log 2>&1
   ```
   Use a 2-hour timeout. If the run exceeds this, kill it and treat as a crash.

5. **Parse**: Extract the output directory from `run.log`, then read the metrics JSON.

6. **Handle crashes**: If the metrics JSON doesn't exist:
   - Run `tail -50 run.log` to read the error.
   - If it's a trivial fix (typo, import error), fix and re-run.
   - If the idea is fundamentally broken, log as `crash` and revert.

7. **Evaluate**:
   - Compare `paper_relative_mse_top20_de` against the current best (lower is better).
   - **If improved**: Status = `keep`. This becomes the new best. The commit stays.
   - **If equal or worse**: Status = `discard`. Revert: `git revert HEAD --no-edit`.
   - **If crashed**: Status = `crash`. Revert: `git revert HEAD --no-edit`.

8. **Log**: Append a row to `autoresearch/<campaign>/results.tsv`.

9. **Update RESEARCH.md**: After every 3 experiments (or after any `keep`), update the campaign's `RESEARCH_*.md` in `autoresearch/<campaign>/` with:
   - Current best metric and what achieved it
   - High-level patterns observed (what kinds of changes help/hurt)
   - Emerging hypotheses for future experiments
   - Any dead ends to avoid

10. **Continue**: Go to step 1.

## What You CAN Modify

- `experiments/configs/` — Hydra config YAML files (hyperparameters, model architecture settings, data overrides)

You should only modify the configs in `experiments/configs/` and `experiments/configs/modality/`. But ideally, that should only be done via command line overrides with hydra, and not modifying the files directly.

## What You CANNOT Modify

- `src/ops_multi_modal/evaluation/` — Evaluation infrastructure is READ-ONLY. The evaluation suite is the ground truth.
- `src/ops_multi_modal/models/` — Model Python source code is READ-ONLY. The model architecture is the ground truth.
- Do NOT add new dependencies or modify `pyproject.toml`.
- Do NOT modify test files.

## Simplicity Criterion

All else being equal, simpler is better:
- Prefer config-only changes (Hydra overrides, YAML edits) over code changes.
- A small improvement that adds ugly complexity is not worth it.
- Removing something and getting equal or better results is a great outcome — that's a simplification win.

## NEVER STOP

Once the experiment loop has begun (after baseline), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be away and expects you to continue working **indefinitely** until manually stopped.

If you run out of ideas:
- Re-read the model source for new angles
- Try combining previous near-misses
- Try more radical architectural changes
- Read `.claude/LEARNINGS.md` for overlooked details
- Revisit discarded ideas with a different twist

## Experiment Strategy: TabICL Multiview (Frozen Inference)

When running on a `tabicl_multiview_*` config, follow this **tiered experiment plan** in order. Each tier builds on what was learned in the previous one. All changes are config-only (Hydra CLI overrides) — no code modifications needed.

### Available Modalities (from `top_modalities` config)

These 7 modalities are the current best set. You may use all of them or subsets, but do NOT add modalities beyond this list:

| Key | Source | Type |
|-----|--------|------|
| `ops_dinov3_phase` | DINOv3 phase microscopy | Vision (OPS) |
| `funk_cellprofiler` | CellProfiler features | Vision (OPS) |
| `biogpt_gene2biogpt` | BioGPT gene embeddings | Text/NLP |
| `esm_gene2esm` | ESM protein embeddings | Protein structure |
| `stringdb_human_medium` | StringDB PPI (medium conf.) | Knowledge graph |
| `stringdb_human_highest` | StringDB PPI (highest conf.) | Knowledge graph |
| `crispr_gene_effect_depmap` | DepMap CRISPR scores | Functional genomics |

### Tier 1 — Fusion & Dimensionality (run first, one at a time)

These are the highest-impact parameters. Test each independently against the baseline.

| # | Override | Values | Why |
|---|---------|--------|-----|
| 1 | `model.fusion_weighting_mode` | `global` | Uncertainty-calibrated weights instead of equal averaging |
| 2 | `model.fusion_weighting_mode` | `ridge_stacking` | Learn per-modality weights via ridge regression in PCA space |
| 3 | `model.fusion_weighting_mode` | `lasso_stacking` | Sparse stacking — may zero out unhelpful modalities |
| 4 | `model.fusion_weighting_mode` | `variance_modulated` | Per-sample variance modulation on top of global calibration |
| 5 | `model.y_pca_n_components` | `64` | Fewer output components — less overfitting risk |
| 6 | `model.y_pca_n_components` | `256` | More output components — capture more gene expression variance |
| 7 | `model.x_pca_n_components` | `64` | Narrower input bottleneck |
| 8 | `model.x_pca_n_components` | `256` | Wider input bottleneck |
| 9 | `model.tabicl_regressor.n_estimators` | `16` | Stronger ensemble (default is 8) |
| 10 | `model.tabicl_regressor.n_estimators` | `32` | Even stronger ensemble (slower) |

After Tier 1, identify the best `fusion_weighting_mode`, best PCA dimensions, and best `n_estimators`. Combine the winners for a combined experiment before moving to Tier 2.

### Tier 2 — Modality Ablation (after finding best fusion/PCA)

Use the best fusion mode from Tier 1. If `ridge_stacking` or `lasso_stacking` won, **first inspect the learned per-modality weights** from the metrics JSON (`per_modality` section) to identify low-weight modalities. Then run ablations:

To drop a modality via Hydra CLI, use the delete syntax: `~model.modality_pickle_paths.<key>`

| # | Drop | Override | Rationale |
|---|------|----------|-----------|
| 11 | `stringdb_human_medium` | `~model.modality_pickle_paths.stringdb_human_medium` | Redundant with highest-confidence StringDB |
| 12 | `stringdb_human_highest` | `~model.modality_pickle_paths.stringdb_human_highest` | Or medium has better coverage |
| 13 | Both StringDB | `~model.modality_pickle_paths.stringdb_human_medium ~model.modality_pickle_paths.stringdb_human_highest` | PPI network may not help |
| 14 | `crispr_gene_effect_depmap` | `~model.modality_pickle_paths.crispr_gene_effect_depmap` | DepMap may not transfer to this cell line |
| 15 | `funk_cellprofiler` | `~model.modality_pickle_paths.funk_cellprofiler` | Redundant with DINOv3 phase (both morphology) |
| 16 | Keep only top-3 | Drop all except the 3 with highest stacking weights | Simpler model, possibly better generalization |

### Tier 3 — Fine-Tuning (after modality selection)

Combine the best settings from Tiers 1-2 and fine-tune secondary parameters:

| # | Override | Values | Why |
|---|---------|--------|-----|
| 17 | `model.stacking_alpha` | `0.01`, `0.1`, `10.0` | Regularization strength (only for stacking modes; default 1.0) |
| 18 | `model.scale_representation` | `false` | Skip input scaling — may preserve meaningful scale differences across modalities |
| 19 | `model.scale_genes` | `false` | Skip gene scaling before PCA |
| 20 | `model.tabicl_regressor.outlier_threshold` | `2.0`, `3.0`, `6.0` | Robustness to outlier perturbations (default 4.0) |
| 21 | `model.tabicl_regressor.n_estimators` | `4` | If gains from more estimators are marginal, try fewer for speed |

### Example Commands

Baseline:
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_multiview_nadig_jurkat data.split_id=0 > run.log 2>&1
```

Tier 1 experiment (fusion mode):
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_multiview_nadig_jurkat data.split_id=0 \
  model.fusion_weighting_mode=ridge_stacking > run.log 2>&1
```

Tier 2 experiment (drop modality):
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_multiview_nadig_jurkat data.split_id=0 \
  model.fusion_weighting_mode=ridge_stacking \
  ~model.modality_pickle_paths.stringdb_human_medium > run.log 2>&1
```

Tier 3 experiment (fine-tune alpha):
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_multiview_nadig_jurkat data.split_id=0 \
  model.fusion_weighting_mode=ridge_stacking model.stacking_alpha=0.1 > run.log 2>&1
```

## Diagnostic Tasks

When a dataset fails to improve under the standard experiment loop, run a **failure mode diagnostic** before attempting more experiments. This characterizes the structural properties of the perturbation response matrix to understand WHY the approach fails.

### K562 Diagnostic (completed 2026-03-16)

K562 showed 0% improvement from NMF+ICA across all configurations. The diagnostic script `experiments/scripts/diagnose_k562.py` runs 4 phases of analysis across all 4 datasets (K562, HepG2, RPE1, Jurkat):

1. **Phase 1 — Spectral Characterization**: SVD spectrum, effective rank, spectral decay, PC score kurtosis, NMF shift pathology
2. **Phase 2 — DE Gene Signal Capture**: PCA reconstruction of top-20 DE genes, per-perturbation effect sizes
3. **Phase 3 — Decomposition Quality**: Reconstruction MSE for PCA/ICA/NMF(128), ICA convergence
4. **Phase 4 — Cross-Dataset Stats**: LogFC distribution, sparsity, gene-gene correlation

**Root cause**: K562's perturbation effects are ~2x weaker than other datasets (logFC std=0.061 vs 0.105–0.129). NMF+ICA rearranges mostly noise. Flat spectrum, Gaussian components, and NMF shift hypotheses were all rejected.

**Outputs** (all at repo root):
- `RESEARCH_K562_DIAGNOSTIC.md` — full interpretive report
- `k562_diagnostic_results.tsv` — combined 4-phase results
- `k562_diagnostic_phase{1,2,3,4}_*.tsv` — per-phase detail TSVs
- `results/k562_diagnostic/*.png` — figures

Usage:
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/diagnose_k562.py \
  --phase all --output-dir results/k562_diagnostic/
```

### When to Run a Diagnostic

Run a diagnostic when:
- A dataset shows <1% improvement after Tier 1–3 experiments
- NMF+ICA uniformly hurts (all configs worse than PCA baseline)
- Modality ablation, y_pca sweeps, and preprocessing changes all show negligible effects

The diagnostic should characterize the logFC matrix structure and produce a RESEARCH document at the repo root explaining the failure mode.
