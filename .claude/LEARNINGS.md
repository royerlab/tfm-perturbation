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

### scGPT ExprDecoder is `model.decoder`, not `model.expr_decoder`
**Problem:** The expression prediction head in scGPT's TransformerModel is stored as `self.decoder` (an `ExprDecoder` instance), not `self.expr_decoder`.
**Fix:** Use `model.decoder(hidden_states)["pred"]` to get predicted expression values.
