# LEARNINGS.md

## Hydra + submitit_slurm

### Hydra `~` delete override does NOT change config hash
**Problem:** Using `~model.modality_pickle_paths.X` to remove a key from the config does not affect the hash Hydra uses for the output directory name. Multiple LOO experiments with different deletions all write to the same `config_name,HASH` directory and overwrite each other.
**Fix:** Use unique `logger.project` names per LOO experiment (e.g., `tabicl_k562_autoresearch_loo_no_esm_gene2esm`). The different project names create separate output directories.

### zsh expands `~` in Hydra overrides
**Problem:** zsh interprets `~model.modality_pickle_paths.X` as user home directory expansion, causing `no such user or named directory` errors.
**Fix:** Use `/bin/bash` (not zsh) when running submit scripts that contain `~` Hydra overrides. Single quotes do not help when the command is run through zsh's `eval`.

### submitit_slurm waits for SLURM job completion
**Problem:** When using `--multirun` with `hydra/launcher=submitit_slurm`, the Python process submits the job to SLURM then BLOCKS until the job completes. This means `wait` in bash scripts will wait for the full SLURM runtime, not just submission.
**Implication:** Batch scripts with `wait` between batches will run for hours. Design accordingly — use `&` for parallelism within a batch, accept that batches run sequentially.

### Config snapshots not embedded in metrics JSON
**Problem:** The `tabicl_multiview_val_metrics.json` files only contain `summary`, `raw`, and `per_modality` keys — not the full model config. This makes it hard to retrospectively identify which experiment produced which result.
**Workaround:** Check `.hydra/overrides.yaml` in sweep dirs, but these only preserve one experiment per shared sweep timestamp directory.

## K562 Dataset Characteristics

### K562 is intractable for TabICL multiview
- MSE range across 14 preprocessing configs: 0.0015 (0.16% variation)
- Compare to nadig_jurkat: 29.4% improvement over 257 experiments
- Root cause: weak perturbation effects (logFC std=0.061, half of other datasets)
- Language model gene embeddings (biogpt, esm) are harmful on K562
- Best result: MSE=0.964839 by removing biogpt_gene2biogpt

### K562 genome-wide (k562_gw) requires >256GB GPU memory
- OOM at 64GB, 128GB, and 256GB
- Genome-wide dataset has many more perturbations than essential-only
- Needs code-level batching optimization or high-memory GPU nodes

## v4 Campaign: Corrected Data Invalidates v1-v3 Findings (2026-03-17)

### NMF+ICA completely fails on corrected data
**Problem:** All NMF+ICA runs produce val MSE 5-8x worse than PCA baseline on corrected data.
**Root cause:** The v1-v3 NMF+ICA improvements (-20% to -40%) were artifacts of data preprocessing issues, not real signal.
**Implication:** Do NOT use NMF, ICA, fusion modes, or cross-decomposition (PLS/CCA) on the corrected presage data. Only PCA-based approaches work.

### scale_genes finding reversed
**Problem:** v1-v3 found scale_genes=false was "universally critical" (+9-11% worse with true). On corrected data, scale_genes=true actually HELPS (-0.4% to -2.9%).
**Implication:** Always re-validate findings when data changes. Do not assume previous hyperparameter optima transfer.

### concat_modality_features is the biggest v4 win
**Finding:** concat_modality_features=true gives -7.5% improvement on rpe1 (0.341 vs 0.369 baseline).
**Mechanism:** Instead of averaging per-modality predictions, concatenating all modality features into one vector lets TabICL learn cross-modality interactions.
**Caveat:** May overfit on some datasets (hepg2 concat: val +2% worse, test -20% better).

### y_pca tuning is the most reliable improvement
**Finding:** Lower y_pca_n_components (32-64 instead of default 128) gives -0.6% to -3.3% improvement across all datasets.
**Recommendation:** Always sweep y_pca as the first optimization step on any new dataset.

## v5 Campaign: nadig_jurkat Deep Dive (2026-03-18)

### Fewer modalities dramatically improve jurkat
**Finding:** Using only 3 modalities (stringdb_highest + stringdb_medium + ops_dinov3_phase) with global fusion achieves val=0.6712 (-12.0% vs baseline, -9.6% vs v4 best). The v4 best was 0.7423 (-2.7%) with all 7 top_modalities.
**Root cause:** Protein/text embeddings (ESM, BioGPT) add noise that dilutes the signal for jurkat. LOO analysis shows dropping ESM or BioGPT each gives -6.5% improvement individually.
**Implication:** Modality selection is dataset-dependent. Don't assume more modalities = better. Always run LOO analysis on new datasets.

### Dotted keys in YAML configs are NOT nested overrides
**Problem:** Writing `logger.project: tabicl-presage-perturb-seq` as a top-level key in a Hydra config YAML creates a literal key named `"logger.project"` — it does NOT override the nested `logger → project` path. The resolved config ends up with both `logger.project` (nested, unchanged) and a top-level `"logger.project"` key (unused).
**Fix:** Always use proper YAML nesting:
```yaml
logger:
  project: tabicl-presage-perturb-seq
```
**Diagnostic:** Check the resolved config with `--cfg job` or inspect W&B debug logs for duplicate keys.

### Hydra inline dict overrides fail
**Problem:** `model.modality_pickle_paths={key:val,...}` CLI overrides cause Hydra `object_type=dict` errors.
**Fix:** Create modality config YAML files (e.g., `experiments/configs/modality/loo_no_esm.yaml`) and use `modality=loo_no_esm` override instead.

## v7 Campaign: y-PCA Ablation (2026-03-23)

### Editable install worktree mismatch
**Problem:** Package was installed in editable mode from worktree `keen-oak-mckw`, but code changes were in `bold-owl-gx28`. SLURM jobs used the old code.
**Fix:** Run `pip install -e .` from the active worktree before submitting SLURM jobs. Always check `pip show ops_multi_modal` editable location matches your working worktree.

### Chained Hydra submissions can hang
**Problem:** Running multiple `--multirun launcher=slurm` submissions chained with `&&` can hang on the second or third submission.
**Fix:** Submit each dataset individually (or use `&` backgrounding). Hydra's submitit launcher can block unexpectedly during config resolution.

## scGPT Integration (2026-03-27)

### scGPT breaks pytorch-lightning and scvi-tools
**Problem:** `pip install scgpt` downgrades pytorch-lightning 2.6→1.9 and scvi-tools 1.2→0.20 due to pinned dependencies. This breaks all existing code.
**Fix:** After installing scgpt, immediately reinstall the correct versions: `pytorch-lightning==2.6.0 scvi-tools==1.2.0 datasets==4.5.0 dill==0.4.0 fsspec==2025.10.0 multiprocess==0.70.18`.

### scGPT torchtext import broken
**Problem:** scGPT's tokenizer depends on `torchtext` which has incompatible C++ symbols with recent PyTorch. Import fails with `undefined symbol: _ZN5torch6detail10class_baseC2E`.
**Fix:** Stub `torchtext` and `torchtext.vocab` in `sys.modules` before importing `scgpt`. Implement a lightweight `_SimpleGeneVocab` that reads vocab.json directly.

### scGPT sequence length limit
**Problem:** scGPT's transformer has max_seq_len=1200 tokens. Feeding all ~15k vocab genes causes CUDA OOM.
**Fix:** Select top 1199 genes by absolute control-mean expression. This covers most of the signal while staying within the model's capacity.

## CD4 GW Dataset (2026-04-01)

### CTRL gene is a real perturbation, not a control
**Problem:** The gene `CTRL` (a serine protease) used to be normalized to `"control"` via a heuristic in `normalize_perturbation_label()`, and an early fix pinned `CTRL` to train. Both behaviours are wrong.
**Correct behaviour:** `normalize_perturbation_label` in `src/ops_multi_modal/utils/preprocessing.py:42-50` already excludes `"ctrl"` from the control aliases. Splits must treat `CTRL` as any other perturbation — free to land in train/val/test according to the random shuffle. Only `"control"` (the merged non-targeting label) goes into train unconditionally.
**Verification:** After regenerating splits, confirm `CTRL` appears in different slots (train/val/test) across the 5 random seeds, not pinned to any one of them.

### BootstrapErrorModel is incompatible with pseudobulk data
**Problem:** `_pseudobulk_from_counts` applies `sum → normalize_total → log1p` to data that is already logFC (values can be negative). `np.log1p` on negative sums produces NaN, which propagates to sklearn's `mean_squared_error`.
**Root cause:** CD4 GW data is 1 row per perturbation (pseudobulk logFC), not single-cell counts. The bootstrap model's cell-level resampling is inapplicable.
**Fix:** Exclude `bootstrap_error` configs from pseudobulk dataset sweeps.

### Parallel Hydra submissions cause multirun dir collisions
**Problem:** Background `&` processes that start within the same second get the same `${now:%Y-%m-%d}/${now:%H-%M-%S}` Hydra output dir. submitit result pickles get mixed up, causing spurious errors.
**Fix:** Stagger parallel submissions with `sleep 2` between each `&` backgrounded Hydra command.

### ALWAYS verify data format BEFORE running any model sweep
**Problem:** CD4 GW `perturb_processed.h5ad` stores logFC in `.X` (log2(Stim48hr_CPM+1) - log2(Rest_CPM+1)), not raw/normalized counts. ALL models in the benchmark assume `.X` contains expression counts (or log-normalized counts). This caused:
- PRESAGE: subtracted control mean from logFC (double-centering), training never converged (20h, no improvement)
- BootstrapError: applied `sum → normalize_total → log1p` to logFC values, producing NaN from `log1p` on negative sums
- All other models: ran but produced meaningless metrics (evaluated logFC as if it were expression)

**Root cause:** The processing script `scripts/process_cd4_gw.py` puts logFC in `.X` and CPM values in `.layers['rest_cpm']` and `.layers['stim48hr_cpm']`. But the benchmark models read `.X` and assume it's expression data.

**Fix:** Either (a) restructure the h5ad so `.X` contains expression counts (e.g. stim48hr_cpm) and logFC goes in a layer, or (b) create model configs that point to the correct layer. The data format MUST match what models expect BEFORE submitting any sweep.

**Signpost:** Always check `adata.X.min()`, `adata.X.max()`, and the processing script to confirm `.X` contains what models expect. If `.X` has negative values, it's NOT expression counts. This should be the FIRST check before creating configs.

### scGPT ExprDecoder is `model.decoder`, not `model.expr_decoder`
**Problem:** The expression prediction head in scGPT's TransformerModel is stored as `self.decoder` (an `ExprDecoder` instance), not `self.expr_decoder`.
**Fix:** Use `model.decoder(hidden_states)["pred"]` to get predicted expression values.

### CD4 GW low metrics are biological signal weakness, not pooling/donor noise (2026-04-30)
**Problem:** Earlier notes attributed the modest CD4 GW headline metrics (TabPFN cosine +0.108, all others ≈ −0.03) to a mix of (a) noisy pooled guide-level pseudobulk, (b) primary-cell donor variability, and (c) genome-wide design. Two of those are wrong:
- (a) `process_cd4_gw_singlecell.py` sums **raw** guide counts before `normalize_total + log1p`. Verified the input `GWCD4i.pseudobulk_merged.h5ad` has integer-valued counts with row sums spanning 23k–2.3M (no normalization applied). Sum-of-sums = sum, so this is mathematically identical to summing all cells across guides directly. Cells per guide: median 49, mean 79, IQR 17–100. Total cells/pert is comparable to or higher than cell-line Perturb-seq.
- (b) Splits are **within-donor** (`research_log_cd4_gw.md` §5), 5 random folds × 2 donors run independently. Cross-donor variability does not enter any individual evaluation.

**Diagnostic that nailed it — logFC effect-size comparison:** compute per-perturbation logFC std (and `|logFC|<0.1` fraction) and compare to K562 GW. CD4 GW D2 std=0.060, K562 GW std=0.194 — **K562 GW signal is ≈3.2× stronger**. Pct of perturbation×gene entries with |logFC|<0.1: 93% on CD4 GW D2 vs 59% on K562 GW. Most genome-wide CD4 knockouts produce ~null transcriptomic responses; there is very little signal for any model to predict. K562 GW essential subset was already flagged as low-SNR in this file (logFC std ≈0.06 there); CD4 GW sits a further 3× below the K562 *genome-wide* level.

**Signpost:** When a benchmark's headline metrics are flat across all learned models, *first* compute per-perturbation logFC std and the |logFC|<0.1 fraction on the processed adata (`pert_X − ctrl_mean`). If std ≲ 0.07 / fraction ≳ 0.9, the ceiling is biological signal, not model capacity. Don't waste time iterating on hyperparameters or featurization — this is a data-quality / experimental-design ceiling. See `experiments/research_log_cd4_gw.md` §15 for the full table and the one-shot reproducer.

## Paper Figures & Tables (2026-04-10)

### Bootstrap MSE measures experimental noise, not an oracle upper bound
**Problem:** Bootstrap has worse Rel. MSE than TabICL on HepG2 (0.608 vs 0.421). Confusing because Bootstrap IS an oracle that uses the actual test perturbation's cells.
**Root cause:** Bootstrap (`BootstrapErrorModel`) hierarchically resamples cells for each perturbation and computes a SINGLE noisy pseudobulk replicate. With median 46 cells/perturbation in HepG2 (no batch structure), a single resample deviates meaningfully from the full-data mean. The bootstrap MSE quantifies **experimental noise** — how much a cell-level resample deviates from the complete pseudobulk.
**Why TabICL beats it:** TabICL learns the perturbation manifold from training data. Its predictions are effectively denoised — exploiting the structure that similar perturbations have similar effects. This lets it predict the true full-data treatment effect more accurately than a single noisy cell resample.
**Takeaway:** For MSE, bootstrap measures the noise floor (not an oracle). Models CAN and SHOULD beat it by learning smooth perturbation structure. For cosine/AUROC/Recall (ranking metrics), bootstrap remains the positive control because it produces realistic profiles preserving neighborhood structure.

### CatBoost perturbseq results missing
**Problem:** `catboost_perturb_seq/` directories have empty `logs/` folders. Only `catboost_topmodalities/` (multi-modal) has complete JSON metrics.
**Consequence:** The combined boxplot figure mixes feature types: CatBoost uses multi-modal features while all other models use Perturb-seq only.

### Result directory dataset name conventions
**Problem:** CatBoost uses shortened dataset names (e.g., `k562_essential` instead of `replogle_k562_essential_unfiltered`). Other models use full names.
**Fix:** Map via `DATASET_ALIASES` dict in plotting scripts.

### LaTeX compilation requires sandbox bypass
**Problem:** `pdflatex` fails under the default sandbox with `pivot_root: Invalid argument`.
**Fix:** Use `dangerouslyDisableSandbox: true` for all LaTeX compilation commands.

### Missing bib entries
**Problem:** `references.bib` only has 4 entries (Feuer, Swelam, Buhler, Qu). Dataset/model citations (Nadig, Replogle, Zhu, Connell, Cui, Lotfollahi) are missing. Using `\citet{}` causes undefined reference warnings.
**Fix:** Use plain text references (e.g., "Nadig et al.") in the appendix until bib entries are added.

## concat_modality_features drops perturbations (2026-04-12)

### Intersection filter makes TabICL vs PRESAGE comparison unfair
**Problem:** `_fit_concatenated` used `set.intersection()` across all modalities — only perturbations present in ALL modalities were kept. With `top_modalities`, funk_cellprofiler has only 40% coverage on k562_gw, so ~60% of perturbations were dropped from train/val/test. PRESAGE evaluates ALL perturbations, so metrics were computed on different sets.
**Fix:** Added `concat_impute_missing=True` parameter (default). Uses union of perturbations; zero-fills missing modality features in PCA space (= mean imputation, same as TabICL's built-in `SimpleImputer` for DataFrames). Applied to `tabicl_multiview.py`, `tabicl_finetuned.py`, and added concat mode to `catboost_multiview.py`.

### TabICL NaN handling only works with DataFrames
**Problem:** TabICL v2.0.1 README claims mean imputation for NaN, but `EnsembleGenerator` rejects numpy arrays with NaN (`ValueError: Input X contains NaN`). The `SimpleImputer` in `TransformToNumerical` only activates when input is a pandas DataFrame (checked via `hasattr(X, "columns")`). Numpy arrays get a pass-through `FunctionTransformer`.
**Fix:** Handle imputation upstream (zero-fill in PCA space) rather than relying on TabICL's built-in pipeline.

### Package installed from wrong repo
**Problem:** `ops_multi_modal` was installed from `/hpc/mydata/giovanni.palla/repos/tabpfn/` not the current repo. Code changes weren't picked up.
**Fix:** `uv pip install -e "." --no-deps --python /hpc/mydata/giovanni.palla/venv/py312/bin/python`. Verify with `python -c "import ops_multi_modal; print(ops_multi_modal.__file__)"`.

### Hydra submitit startup delay with many parallel submissions
**Problem:** 60 concurrent `--multirun launcher=slurm` processes each take ~10 min to resolve configs and call sbatch. SLURM queue appears empty during this time.
**Fix:** Be patient. Check `ps aux | grep train.py` to confirm processes are running. Jobs appear in `squeue` once sbatch is called.

### NEVER fabricate BibTeX references
**Problem:** When adding the zscape zebrafish section to the paper, I invented two BibTeX entries (Wagner2018-zscape and Schraivogel2023-prophet) with made-up authors, journals, volumes, and DOIs. Both were completely wrong.
**Root cause:** LLMs hallucinate citation metadata. I do not have reliable knowledge of exact author lists, publication years, journal names, or DOIs.
**Fix:** NEVER add references to `references.bib` unless the user explicitly provides the full citation or asks you to look it up. Use `\citep{}` with a placeholder key and tell the user they need to add the bib entry, or leave the text without a citation and flag it for the user to fill in.

### SCIPY_ARRAY_API=1 required for ALL models, not just TabPFN
**Problem:** `tabpfn` is imported transitively via `ops_multi_modal.models.transcriptomics.__init__` (which imports all model modules). This means ANY model instantiation — TabICL, CatBoost, etc. — triggers `from tabpfn import TabPFNRegressor`, which fails without `SCIPY_ARRAY_API=1`.
**Fix:** Always set `export SCIPY_ARRAY_API=1` inside the sbatch `--wrap` for ALL benchmark scripts, not just TabPFN ones. The env var must be set before Python imports, so it goes at the top of the wrap command.

### Always verify the installed code contains the experimental branch BEFORE submitting SLURM jobs
**Problem (2026-04-17):** The interp-Q1 support-set ablation silently produced identical "FPS" and "random" results because the `_fps_select` method and `train_selection` dispatch branch were not yet in the `src/ops_multi_modal/models/transcriptomics/tabicl_multiview.py` picked up at SLURM job start time. Hydra still wrote `train_selection: fps_effect` to the resolved config — but the model's `__init__` did not accept that kwarg, so it was swallowed by `**kwargs` and the code silently fell through to the default `random.choice` branch. Per-fold cosine metrics matched to 5–6 decimals across both arms as a result.
**Root cause:** I relied on the research log's "code landed" changelog entry without verifying that the `_fps_select` method was actually on disk and imported at submission time. `git log --format=%ai` for the relevant file showed the FPS commit (`8b06004`) landed **after** the SLURM submission timestamp.
**Fix:** Before submitting any ablation that depends on new code paths, run a one-liner smoke test against the same interpreter the jobs will use:
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python -c "
from ops_multi_modal.models.transcriptomics.tabicl_multiview import TabICLMultiviewModel
import inspect
sig = inspect.signature(TabICLMultiviewModel.__init__)
assert 'train_selection' in sig.parameters, 'FPS branch not installed!'
assert hasattr(TabICLMultiviewModel, '_fps_select'), 'FPS branch not installed!'
print('OK')
"
```
If it fails or raises, **do not submit**. Also check `git status` / `git log -1 -- <file>` to confirm the commit containing the new code is already present on the checked-out branch and — critically — installed in the target venv (editable install picks up disk state at import time, so an uncommitted working-tree change is fine **only if** the submit runs from the same checkout).

### Verify the call path — not just the method's existence (addendum 2026-04-17)
**Continuation of the FPS ablation bug.** After confirming `hasattr(TabICLMultiviewModel, '_fps_select')` and that `train_selection` was in the `__init__` signature, I resubmitted the FPS arm — and the numbers were still identical to random to 5 decimals. The reason: the runs set `concat_modality_features: true`, which dispatches to `_fit_concatenated()`, not `_fit_single_modality()`. The `_fps_select` branch was only wired into `_fit_single_modality`; `_fit_concatenated` had its own copy of the pct_train subsampling that unconditionally used `rng.choice`.
**Lesson:** Class-level `hasattr`/signature checks don't prove the FPS code is on the hot path. Before declaring a fix live, trace the branch that is actually executed for the experimental config:
```bash
grep -n "pct_train\|train_selection\|subsampled" src/.../tabicl_multiview.py
```
If there are multiple `pct_train` gates (one per code path), every path that can be reached by the target config must dispatch on `train_selection`. Also: a strategy-conditioned log line (e.g., `"... (%s): subsampled ..."` that prints `self.train_selection`) is a cheap runtime witness — if the log shows `(fps_effect)` you know the FPS branch ran; if it just shows `subsampled` with no strategy, a different (un-patched) code path is active.
