# Zscape Zebrafish Research Log

## Dataset Overview

The **zscape** dataset is a zebrafish genetic perturbation atlas (~2.7M cells) profiled with scRNA-seq across:
- **28 perturbations** (single gene knockouts, combinatorial perturbations, mutant variants, and controls)
- **5 timepoints** (18, 24, 36, 48, 72 hpf)
- **99 broad cell types**

The prediction task is: given (cell_type, perturbation, timepoint), predict the **proportion** of that cell type in the embryo. Data lives in `/hpc/projects/icd.fast.ops/multpert/zscape/`.

### Data processing pipeline

1. `scripts/zebrafish/process_zscape.py` — Processes raw h5ad into Prophet-compatible format:
   - Cell type proportions per embryo (averaged across replicates per condition)
   - Prophet training DataFrame: each row = (cell_line, iv1, iv2, phenotype, value)
   - Three embedding CSVs: cell state (300 HVGs), treatment (300 PCA from gene-level SVD), phenotype (99 cell type proportions per timepoint)
2. `scripts/zebrafish/create_cv_splits.py` — 5-fold CV splits holding out perturbation families (related genes kept together). Controls always in training set.

### Cross-validation design

| Fold | Held-out perturbations | Conditions |
|------|----------------------|------------|
| 0 | tbx16, tbx16-mut, tbx16-msgn1, tbx16-tbx16l, foxi1, wnt3a-wnt8 | 16 |
| 1 | mafba, mafba-mut, cdx4, cdx4-cdx1a, phox2a | 14 |
| 2 | noto, noto-mut, hgfa, hgfa-mut, smo, tbxta | 15 |
| 3 | met, met-mut, egr2b, epha4a, tbx1, zc4h2 | 15 |
| 4 | tfap2a, tfap2a-foxd3, foxd3, hand2, hoxb1a | 21 |

---

## 2026-04-14: Prophet training (5-fold CV)

### Setup

- **Model**: Prophet Transformer (646K params)
- **Config**: `scripts/zebrafish/prophet_config.yaml` — 128-dim, 2 layers, 1 head, 50k steps, early stopping (patience 10 on R2_validation)
- **Script**: `scripts/zebrafish/train_prophet_zscape.py`
- **Outputs per fold**: `predictions.csv`, `metrics_per_condition.csv`, `metrics_summary.csv`, best checkpoint

### Smoke test (fold 0, 500 steps)

Verified end-to-end: training, checkpoint loading, prediction, metric computation all work.
- Spearman: 0.18 +/- 0.10 (16 conditions) — expected to improve with full 50k steps
- R2: -6.98 (negative, model barely trained)

### How to run all 5 folds

From the repo root:

```bash
bash scripts/zebrafish/submit_prophet_zscape.sh
```

This submits 5 SLURM jobs (1 GPU each, 64G RAM, 4h wall time). Monitor with:

```bash
squeue -u $USER
```

Results will be in `/hpc/projects/icd.fast.ops/multpert/zscape/results/prophet/fold_{0..4}/`.

---

## 2026-04-14: Baseline models (5-fold CV)

### Setup

- **Script**: `scripts/zebrafish/train_baselines_zscape.py` — single script, 5 model types
- **Models**:
  - **mean**: predict mean training proportion per (cell_type, timepoint) — no learning
  - **bootstrap**: resample training perturbations 100x, compute mean ± std — error estimation
  - **catboost**: CatBoostRegressor on concatenated embeddings (iv+cl+ph = 699 features)
  - **tabicl**: TabICLRegressor on same 699 features
  - **tabpfn**: TabPFNRegressor on same 699 features
- **Same outputs as Prophet**: `predictions.csv`, `metrics_per_condition.csv`, `metrics_summary.csv`
- **Submission**: `scripts/zebrafish/submit_baselines_zscape.sh` — 25 SLURM jobs (5 models x 5 folds)

### Smoke test results (fold 0)

| Model | Spearman | R2 |
|-------|----------|-----|
| mean | 0.936 ± 0.026 | 0.579 ± 0.226 |
| bootstrap | 0.936 ± 0.026 | 0.581 ± 0.222 |
| tabicl | 0.934 ± 0.024 | 0.604 ± 0.167 |
| tabpfn | 0.932 ± 0.025 | 0.586 ± 0.169 |
| catboost | 0.910 ± 0.025 | 0.582 ± 0.200 |
| prophet (500 steps) | 0.179 ± 0.105 | -6.976 ± 9.229 |

Note: mean baseline has high Spearman because cell type proportions are dominated by the same abundant types across perturbations. The real test is whether models beat mean on the *perturbation-specific* deviations. Tabular models (catboost/tabicl/tabpfn) use concatenated Prophet embeddings as 699-dim input features (iv=300 + cl=300 + ph=99).

### Submitted 2026-04-14

All 30 jobs submitted:
- 25 baseline jobs (30996282–30996306): mean/bootstrap on CPU, catboost/tabicl/tabpfn on GPU
- 5 Prophet jobs (30996307–30996311): GPU, 50k steps

```bash
squeue -u $USER  # monitor
```

### Final results (5-fold CV, all 30 jobs completed)

| Model | Spearman (5-fold) | R2 (5-fold) |
|-------|-------------------|-------------|
| Bootstrap | 0.961 ± 0.018 | 0.787 ± 0.129 |
| Mean | 0.960 ± 0.018 | 0.785 ± 0.129 |
| **TabPFN** | **0.958 ± 0.020** | **0.798 ± 0.129** |
| TabICL | 0.935 ± 0.024 | 0.662 ± 0.243 |
| CatBoost | 0.914 ± 0.013 | 0.791 ± 0.126 |
| Prophet | 0.828 ± 0.026 | 0.755 ± 0.115 |

Key findings:
- **TabPFN achieves best R2** (0.798), outperforming all models including non-parametric baselines
- Mean/Bootstrap baselines have high Spearman (~0.96) because cell type proportions are dominated by the same abundant types across perturbations
- On R2 (which penalizes magnitude errors), TabPFN and CatBoost outperform the Mean baseline
- **Prophet underperforms** all baselines (Spearman 0.828, R2 0.755), suggesting its Transformer architecture doesn't transfer well to compositional prediction
- TabICL has high fold-to-fold variance (R2 std=0.243), likely sensitivity to which perturbation families are held out
- Prophet early-stopped around epoch 66-74 (~25 min/fold), hardcoded patience=10 in Prophet code

### Paper additions

Results added to the paper:
- New Section 4.5 "Zebrafish developmental perturbation atlas" in Results
- Table `paper/tables/zscape_results.tex`
- References for zscape (Wagner 2018) and Prophet (Schraivogel 2023)
- Updated abstract, intro, discussion, conclusion, appendix dataset descriptions, and baseline details
- Analysis notebook: `paper/scripts/analyze_zscape_results.ipynb`
