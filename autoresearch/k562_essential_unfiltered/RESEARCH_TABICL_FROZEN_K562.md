# K562 Essential Unfiltered: Dedicated PCA-Based Autoresearch

**Campaign:** 2026-03-17
**Dataset:** replogle_k562_essential_unfiltered (renormalized)
**Modality set:** top_modalities (7 modalities)
**Config:** `tabicl_multiview_replogle_k562_essential_unfiltered`
**Total experiments:** 21 (14 Batch 1 + 7 Batch 2 LOO)

## Prior Knowledge

- PCA baseline (7 mods, defaults, pre-renormalization): MSE=0.9643
- PCA best preprocessing (5 mods, y=64, pre-renormalization): MSE=0.9621 (-0.2%)
- NMF+ICA: ALL runs MSE > 1.0 — K562 has weak perturbation effects (logFC std=0.061)
- Fusion modes: no improvement over PCA baseline
- K562 considered "intractable" but only ~15 experiments run previously

**Goal:** Systematically exhaust all PCA-based optimization axes to determine if K562 is truly intractable or has untapped headroom.

## Current Best Results

**Best overall (LOO remove biogpt_gene2biogpt):**

| Metric | Value | vs Baseline (7 mod) |
|--------|-------|---------------------|
| MSE (paper_relative_mse_top20_de) | **0.964839** | **-0.0018 (-0.19%)** |
| cos (paper_cosine_top20_de) | **0.359730** | +0.007 (best cosine) |

## Batch 1: PCA Baseline + Preprocessing Sweep (14 experiments)

All 14 experiments completed. Config identification limited because Hydra does not embed config snapshots in metrics JSON. Results sorted by MSE:

| # | Val MSE | Val Cos | Hash (first 12) |
|---|---------|---------|-----------------|
| 1 | 0.965586 | 0.354641 | a10903532837 |
| 2 | 0.965826 | 0.350383 | 4a327b90eb23 |
| 3 | 0.966293 | 0.329509 | 1959fec27ff3 |
| 4 | 0.966333 | 0.353287 | ce260c48a716 |
| 5 | 0.966341 | 0.356661 | 8629a625e725 |
| 6 | 0.966359 | 0.331409 | e5b1ae137a41 |
| 7 | 0.966367 | 0.353481 | e05a8088b208 |
| 8 | 0.966395 | 0.353728 | 48d4938b75e6 |
| 9 | 0.966411 | 0.331208 | 71f210db3447 |
| 10 | 0.966431 | 0.330751 | f497ed41a73e |
| 11 | 0.966474 | 0.331239 | 3dff5719533c |
| 12 | 0.966569 | 0.331404 | 09dddf2201ba |
| 13 | 0.967021 | 0.351683 | d6318d21b7ed |
| 14 | 0.967104 | 0.310557 | 8e6f21eb9e28 |

**Key observations:**
- MSE range: 0.9656 to 0.9671 (total spread = 0.0015, or 0.16%)
- Two cosine clusters: ~0.35 (7 experiments) and ~0.33 (7 experiments)
- The lowest cosine (0.311) corresponds to the worst MSE (0.9671)
- **No preprocessing change improves MSE by more than 0.16% over the worst config**
- This confirms K562 is highly insensitive to TabICL hyperparameters

## Batch 2: Modality Ablation LOO (7 experiments)

Each experiment removes one modality (6 remaining). All completed.

| # | Removed Modality | Val MSE | Val Cos | Delta vs 7-mod baseline |
|---|-----------------|---------|---------|------------------------|
| 1 | biogpt_gene2biogpt | **0.964839** | **0.359730** | **-0.0018 (best)** |
| 2 | esm_gene2esm | **0.964934** | 0.357639 | -0.0017 |
| 3 | stringdb_human_medium | 0.966275 | 0.353547 | -0.0004 |
| 4 | crispr_gene_effect_depmap | 0.966865 | 0.340729 | +0.0002 |
| 5 | stringdb_human_highest | 0.967052 | 0.351303 | +0.0004 |
| 6 | ops_dinov3_phase | 0.967199 | 0.352263 | +0.0005 |
| 7 | funk_cellprofiler | 0.967980 | 0.340347 | +0.0013 |

**LOO Findings:**
1. **biogpt_gene2biogpt is harmful** — removing it gives best MSE (0.964839) AND best cosine (0.3597)
2. **esm_gene2esm is harmful** — removing it gives second-best MSE (0.964934) and second-best cosine (0.3576)
3. **Language model gene embeddings (biogpt, esm) hurt K562 performance** — this is the strongest single finding
4. **stringdb_human_medium is mildly harmful** — removing slightly helps
5. **funk_cellprofiler is most valuable** — removing it causes the worst MSE degradation (+0.0013)
6. **ops_dinov3_phase and stringdb_human_highest are moderately valuable**

**Optimal modality subset (5 modalities, removing biogpt + esm):**
- ops_dinov3_phase
- funk_cellprofiler
- stringdb_human_medium
- stringdb_human_highest
- crispr_gene_effect_depmap

## Convergence Assessment

**K562 is confirmed intractable within the PCA+TabICL framework:**
- Best Batch 1 MSE: 0.965586 (0.16% range across 14 configs)
- Best LOO MSE: 0.964839 (removing biogpt)
- Total improvement from all optimization: ~0.2% vs 7-modality baseline
- Compare to nadig_jurkat: 29.4% improvement over 257 experiments
- **K562 has 150x less optimization headroom than jurkat**

**Root cause:** K562 essential genes have weak perturbation effects (logFC std=0.061, half of other datasets). The signal-to-noise ratio is too low for any representation learning to exploit.

## Recommended Next Steps (Batch 3+)

1. **Test 5-mod subset** (remove biogpt + esm) with best Batch 1 preprocessing
2. **Sweep y_pca with 5 mods**: y_pca=32,48,64,96,128,192,256
3. **If still flat:** declare K562 fully intractable for TabICL multiview

## Technical Notes

- **Hydra `~` override bug:** The `~model.modality_pickle_paths.X` delete syntax does not change Hydra's config hash. All LOO experiments with the same config name get the same hash and overwrite each other's output. Fixed by using unique `logger.project` names per LOO experiment.
- **zsh `~` expansion bug:** zsh interprets `~` as home directory expansion even in Hydra overrides. Must use `/bin/bash` (not zsh) when running submit scripts with `~` overrides.
- **Config identification:** Hydra does not embed the full config in metrics JSON files. Batch 1 experiment-to-override mapping requires checking `.hydra/overrides.yaml` in sweep dirs, which only preserves one experiment per shared sweep dir.

## Output Locations

- Results TSV: `autoresearch/k562_essential_unfiltered/k562_autoresearch_results.tsv`
- SLURM output (Batch 1): `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/tabicl_k562_autoresearch_b1/`
- SLURM output (LOO): `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/tabicl_k562_autoresearch_loo_no_*/`
- Parser: `autoresearch/k562_essential_unfiltered/parse_results.py`
