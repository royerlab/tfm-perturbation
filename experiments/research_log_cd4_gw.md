# CD4 Genome-Wide (CD4 GW) Benchmark — Research Log

**Campaign dates**: 2026-04-01 to 2026-04-04
**W&B project**: `cd4_gw`
**Results directory**: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/cd4_gw/`

---

## 1. Objective

Benchmark perturbation prediction models on CD4+ T cells from a genome-wide CRISPR screen, evaluating each of two donors independently across 5 cross-validation folds. This dataset differs from prior benchmarks (Replogle K562/RPE1, Nadig HepG2/Jurkat) in that it uses guide-level pseudobulk from a genome-wide screen, resulting in very low logFC variance — most perturbations have weak effects.

## 2. Dataset

### Source data

- **Raw pseudobulk**: `/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.pseudobulk_merged.h5ad`
- **DE statistics**: `/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.DE_stats.h5ad`
- **Processing script**: `scripts/process_cd4_gw_singlecell.py`

### Donors

| Donor | donor_id | Dataset name |
|-------|----------|-------------|
| D1 | CE0008162 | `cd4_gw_d1` |
| D2 | CE0006864 | `cd4_gw_d2` |

### Processing pipeline

1. Filter to donor + Stim48hr condition + quality guides (`keep_for_DE=True`)
2. Map guides to perturbed gene names; non-targeting guides labeled as `"control"` (~944 control guides)
3. Set `var_names` to gene symbols (matching perturbation names)
4. Normalize: `normalize_total(target_sum=1e4)` + `log1p`
5. HVG filtering: top 5000 highly variable genes
6. Save as `perturb_processed.h5ad`
7. Extract DEGs from `DE_stats` per perturbation: top 2000 by absolute DESeq2 log fold-change, saved as `merged.degs.json`

### Output data

- **Processed data**: `/hpc/projects/icd.fast.ops/multpert/presage/data/cd4_gw_d{1,2}/perturb_processed.h5ad`
- **DEGs cache**: `/hpc/projects/icd.fast.ops/multpert/presage/data/cd4_gw_d{1,2}/degs/`
- **CV splits**: `/hpc/projects/icd.fast.ops/multpert/presage/splits/cd4_gw_d{1,2}_random_splits/seed_{0..4}.json`

### Data characteristics

- Guide-level pseudobulk (~2 guides per gene)
- Already log-normalized (not raw counts)
- LogFC variance is very low: std ≈ 0.057, 93% of values within ±0.1
- Most genome-wide perturbations have weak effects

## 3. Models

### 3.1 Mean Baseline

Predicts the mean training logFC for all test perturbations. Degenerates to near-zero predictions due to averaging ~6700 near-zero logFCs.

- **Config**: `mean_baseline_cd4_gw_d{1,2}`
- **Model config**: `model: transcriptomics/mean_baseline`

### 3.2 Bootstrap Error

Hierarchical bootstrap noise floor. Uses mean aggregation (not sum+normalize) for log-normalized guide-level data.

- **Config**: `bootstrap_error_cd4_gw_d{1,2}`
- **Model config**: `model: transcriptomics/bootstrap_error`

### 3.3 PRESAGE (+Perturb-seq)

Neural perturbation predictor with held-out Perturb-seq pseudobulk embeddings as cross-modality priors.

- **Config**: `presage_cd4_gw_d{1,2}_perturbseq`
- **Model config**: `model: transcriptomics/presage/cd4_gw_d{1,2}_perturbseq`
- **Key hyperparameters**: `learning_rate=1.35e-3`, `weight_decay=1e-15`, `batch_size=256`, `item_hidden_size=1024`, `pathway_item_hidden_size=256`, `pathway_item_nlayers=3`

### 3.4 scGPT

Foundation model fine-tuned for perturbation prediction.

- **Config**: `scgpt_cd4_gw_d{1,2}`
- **Model config**: `model: transcriptomics/scgpt/cd4_gw_d{1,2}`
- **Key hyperparameters**: `batch_size=16`
- **SLURM override**: `mem_gb=256`

### 3.5 TabICL Multiview (+Perturb-seq)

In-context learning with concatenated Perturb-seq modality features.

- **Config**: `tabicl_multiview_cd4_gw_d{1,2}_perturbseq`
- **Model config**: `model: transcriptomics/tabicl_multiview_base`
- **Modality config**: `modality: top_plus_perturbseq_cd4_gw_d{1,2}`
- **Setting**: `concat_modality_features: true`

### 3.6 CatBoost Top-mod (+Perturb-seq)

Gradient boosting baseline with concatenated Perturb-seq features.

- **Config**: `catboost_topmod_cd4_gw_d{1,2}_perturbseq`
- **Model config**: `model: transcriptomics/catboost_multiview_base`
- **Modality config**: `modality: top_plus_perturbseq_cd4_gw_d{1,2}`
- **Setting**: `pct_train: 1.0`

### 3.7 scLAMBDA

VAE-based perturbation predictor. Originally excluded (VAE needs many cells, not suited for guide-level pseudobulk), reintroduced for completeness.

- **Config**: `sclambda_cd4_gw_d{1,2}`
- **Model config**: `model: transcriptomics/sclambda/cd4_gw_d{1,2}`
- **Key hyperparameters**: `batch_size=256`, `ctrl_size=null`

## 4. Cross-modality priors (Perturb-seq)

TabICL, CatBoost, and PRESAGE use pseudobulk embeddings from 5 held-out Perturb-seq datasets. Since CD4 is a distinct cell type from all 5, no leakage exclusion is needed.

| Modality key | Source dataset | Pickle path |
|-------------|---------------|-------------|
| `perturbseq_k562_gw` | Replogle K562 GW | `.../replogle_k562_gw_pseudobulk.pkl` |
| `perturbseq_k562_essential` | Replogle K562 Essential | `.../replogle_k562_essential_unfiltered_pseudobulk.pkl` |
| `perturbseq_rpe1_essential` | Replogle RPE1 Essential | `.../replogle_rpe1_essential_unfiltered_pseudobulk.pkl` |
| `perturbseq_hepg2` | Nadig HepG2 | `.../nadig_hepg2_pseudobulk.pkl` |
| `perturbseq_jurkat` | Nadig Jurkat | `.../nadig_jurkat_pseudobulk.pkl` |

Pickle base path: `/hpc/projects/icd.fast.ops/multpert/presage/cache/perturbseq_pseudobulk/`

**Modality coverage fix (2026-04-03)**: The original modality configs included 12 modalities (7 non-perturbseq + 5 perturbseq). In `concat_modality_features` mode, features are required for every perturbation, so the gene intersection across all modalities determines coverage. Some non-perturbseq modalities with limited gene coverage (e.g. 1001 genes) collapsed the intersection from ~2230 val perturbations to just 26. Fixed by removing the 7 non-perturbseq modalities, leaving only 5 Perturb-seq pickles (intersection ~1984 genes, ~207 val / ~189 test perturbations).

## 5. SLURM configuration

All jobs submitted via Hydra + submitit with `launcher=slurm`.

| Parameter | Value |
|-----------|-------|
| Timeout | 1440 min (24h) |
| CPUs | 8 |
| GPUs | 1 |
| Memory | 128 GB (256 GB for scGPT) |
| Partition | gpu |
| Array parallelism | 5 |
| Setup | `source /hpc/mydata/giovanni.palla/venv/py312/bin/activate` |

## 6. Submission

### Main batch (60 jobs)

```bash
bash scripts/submit_cd4_gw_all.sh
```

6 models × 2 donors × 5 folds = 60 jobs. scLAMBDA excluded from this script.

### scLAMBDA batch (10 jobs)

```bash
PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
$PYTHON experiments/scripts/train.py --config-name sclambda_cd4_gw_d1 --multirun launcher=slurm data.split_id=0,1,2,3,4 &
sleep 2
$PYTHON experiments/scripts/train.py --config-name sclambda_cd4_gw_d2 --multirun launcher=slurm data.split_id=0,1,2,3,4 &
wait
```

**Total: 70 SLURM jobs** (7 models × 2 donors × 5 folds).

## 7. Results — Aggregated across 5 folds (mean +/- std)

### Donor D1

| Model | MSE | Cos Sim | AUROC | Recall@10 | Top20 Cos DE | Top20 relMSE DE | KNN AUROC | KNN Recall |
|-------|-----|---------|-------|-----------|-------------|----------------|-----------|------------|
| Mean Baseline | 0.995 +/- 0.001 | -0.002 +/- 0.002 | 0.499 +/- 0.001 | 0.004 +/- 0.000 | 0.150 +/- 0.021 | 0.974 +/- 0.002 | 0.500 +/- 0.000 | 0.000 +/- 0.000 |
| **Bootstrap Error** | **0.284 +/- 0.009** | **0.883 +/- 0.003** | **0.976 +/- 0.001** | **0.618 +/- 0.005** | **0.919 +/- 0.003** | **0.168 +/- 0.014** | **0.747 +/- 0.002** | **0.494 +/- 0.005** |
| PRESAGE (+Pseq) | 1.000 +/- 0.003 | 0.022 +/- 0.015 | 0.503 +/- 0.006 | 0.017 +/- 0.001 | -0.173 +/- 0.097 | 0.987 +/- 0.006 | 0.500 +/- 0.000 | 0.001 +/- 0.001 |
| CatBoost (+Pseq) | 0.989 +/- 0.001 | 0.029 +/- 0.005 | 0.524 +/- 0.002 | 0.011 +/- 0.001 | 0.078 +/- 0.016 | 0.942 +/- 0.005 | 0.500 +/- 0.000 | 0.001 +/- 0.001 |
| TabICL (+Pseq) | 1.018 +/- 0.008 | 0.081 +/- 0.008 | 0.548 +/- 0.012 | 0.075 +/- 0.010 | 0.206 +/- 0.038 | 0.874 +/- 0.024 | 0.503 +/- 0.002 | 0.006 +/- 0.003 |
| scGPT | 1.001 +/- 0.000 | 0.042 +/- 0.007 | 0.500 +/- 0.002 | 0.016 +/- 0.001 | -0.166 +/- 0.011 | 0.992 +/- 0.001 | 0.500 +/- 0.000 | 0.000 +/- 0.000 |
| scLAMBDA | 0.995 +/- 0.001 | 0.042 +/- 0.009 | 0.512 +/- 0.006 | 0.006 +/- 0.001 | -0.266 +/- 0.045 | 0.978 +/- 0.002 | 0.500 +/- 0.000 | 0.000 +/- 0.000 |

### Donor D2

| Model | MSE | Cos Sim | AUROC | Recall@10 | Top20 Cos DE | Top20 relMSE DE | KNN AUROC | KNN Recall |
|-------|-----|---------|-------|-----------|-------------|----------------|-----------|------------|
| Mean Baseline | 0.990 +/- 0.001 | 0.004 +/- 0.007 | 0.500 +/- 0.001 | 0.004 +/- 0.000 | -0.019 +/- 0.069 | 0.959 +/- 0.003 | 0.500 +/- 0.000 | 0.000 +/- 0.000 |
| **Bootstrap Error** | **0.318 +/- 0.010** | **0.876 +/- 0.003** | **0.975 +/- 0.001** | **0.595 +/- 0.002** | **0.916 +/- 0.004** | **0.184 +/- 0.011** | **0.735 +/- 0.005** | **0.470 +/- 0.010** |
| PRESAGE (+Pseq) | 0.997 +/- 0.003 | 0.036 +/- 0.013 | 0.512 +/- 0.007 | 0.017 +/- 0.001 | -0.073 +/- 0.033 | 0.973 +/- 0.007 | 0.500 +/- 0.001 | 0.001 +/- 0.002 |
| CatBoost (+Pseq) | 0.976 +/- 0.002 | 0.053 +/- 0.003 | 0.538 +/- 0.002 | 0.014 +/- 0.000 | 0.073 +/- 0.018 | 0.921 +/- 0.010 | 0.501 +/- 0.000 | 0.002 +/- 0.000 |
| TabICL (+Pseq) | 0.957 +/- 0.007 | 0.130 +/- 0.014 | 0.581 +/- 0.010 | 0.081 +/- 0.005 | 0.318 +/- 0.028 | 0.781 +/- 0.026 | 0.505 +/- 0.002 | 0.009 +/- 0.005 |
| scGPT | 1.001 +/- 0.001 | 0.060 +/- 0.012 | 0.500 +/- 0.001 | 0.017 +/- 0.001 | -0.156 +/- 0.023 | 0.993 +/- 0.001 | 0.500 +/- 0.000 | 0.000 +/- 0.000 |
| scLAMBDA | 0.986 +/- 0.002 | 0.053 +/- 0.008 | 0.516 +/- 0.002 | 0.008 +/- 0.001 | -0.237 +/- 0.019 | 0.958 +/- 0.008 | 0.500 +/- 0.000 | 0.001 +/- 0.000 |

## 8. Completion status

All 70/70 jobs completed successfully (2026-04-04). Each produced both val and test metrics.

| Model | d1 folds | d2 folds |
|-------|----------|----------|
| Mean Baseline | 5/5 | 5/5 |
| Bootstrap Error | 5/5 | 5/5 |
| PRESAGE (+Perturb-seq) | 5/5 | 5/5 |
| TabICL Multiview (+Perturb-seq) | 5/5 | 5/5 |
| CatBoost Top-mod (+Perturb-seq) | 5/5 | 5/5 |
| scGPT | 5/5 | 5/5 |
| scLAMBDA | 5/5 | 5/5 |

## 9. Key observations

1. **Bootstrap Error dominates all other models** across every metric. This is expected: GW screen logFCs have very low variance (std ≈ 0.057), so resampling from the same data distribution captures most of the signal. The bootstrap essentially measures experimental noise floor — and all models fail to exceed it.

2. **All predictive models perform near chance level**. MSE ≈ 1.0 (normalized), cosine similarity near zero, AUROC near 0.5. This includes both simple baselines (Mean) and complex models (PRESAGE, scGPT, scLAMBDA).

3. **TabICL shows marginal improvement** over other predictive models (d1: cosine 0.081 +/- 0.008, d2: 0.130 +/- 0.014) but still far below Bootstrap Error (~0.88). Slightly better on D2 than D1.

4. **Mean Baseline degenerates**: averaging ~6700 near-zero logFCs yields near-zero predictions for all test perturbations.

5. **Signal-to-noise challenge**: the GW screen signal is fundamentally weak. Most perturbations produce negligible expression changes, making prediction from prior information (Perturb-seq embeddings, foundation model embeddings) extremely difficult.

6. **D1 vs D2 consistency**: Bootstrap Error is slightly better on D1 (MSE 0.284 vs 0.318, KNN Recall 0.494 vs 0.470). Predictive models show similar trends across both donors, with D2 marginally better for TabICL and CatBoost.

## 10. Known issues and fixes during campaign

1. **BootstrapError NaN on log-normalized data** (2026-04-01): Original `_pseudobulk_from_counts` applied `sum → normalize_total → log1p` to already log-normalized data, producing NaN. Fixed by detecting log-normalized input (`X.max() <= 1000`) and switching to simple mean aggregation.

2. **CTRL gene / control label collision** (2026-04-01): The gene CTRL (serine protease) normalizes to "control" via `normalize_perturbation_label()`, causing train/test overlap. Fixed by excluding both "control" and "CTRL" from KFold splitting.

3. **Modality intersection collapse** (2026-04-03): Non-perturbseq modalities with limited gene coverage (e.g. 1001 genes) collapsed the perturbation intersection from ~2230 to 26. Fixed by using only the 5 Perturb-seq modalities.

4. **Data format mismatch** (2026-04-01): Initial processing stored logFC in `.X`, but all models expect expression counts. Reprocessed to store log-normalized expression (normalize_total + log1p) instead.

5. **Hydra multirun directory collisions** (2026-04-01): Parallel `&` submissions within the same second got identical output dirs. Fixed with `sleep 2` staggering.

6. **scGPT decoder attribute** (2026-04-02): Expression prediction head is `model.decoder`, not `model.expr_decoder`. Fixed in model wrapper.

## 11. Effect size stratification analysis (2026-04-06)

To test the "weak training signal" hypothesis, we stratified test perturbations by effect size (L2 norm of logFC across 5000 genes) and recomputed per-group metrics for the Mean Baseline.

**Script**: `scripts/stratify_cd4_gw_by_effect_size.py`

### Effect size distribution

| Statistic | D1 (11,154 perts) | D2 (11,293 perts) |
|-----------|-------------------|-------------------|
| Mean | 4.84 | 4.22 |
| Median | 4.30 | 3.68 |
| Max | 24.76 | 24.14 |
| 90th percentile | 7.21 | 6.35 |

### Mean Baseline stratified by effect size (aggregated across 5 folds)

**Donor D1:**

| Bin | N perts | Mean effect size | Cosine Sim | Normalized MSE |
|-----|---------|-----------------|------------|----------------|
| Bottom 50% | 1116 | 3.50 | 0.002 +/- 0.005 | 1.012 +/- 0.001 |
| 50-75% | 557 | 4.85 | 0.057 +/- 0.006 | 0.997 +/- 0.001 |
| 75-90% | 335 | 6.22 | 0.099 +/- 0.011 | 0.992 +/- 0.001 |
| Top 10% | 223 | 9.41 | 0.185 +/- 0.020 | 0.987 +/- 0.002 |

**Donor D2:**

| Bin | N perts | Mean effect size | Cosine Sim | Normalized MSE |
|-----|---------|-----------------|------------|----------------|
| Bottom 50% | 1129 | 3.06 | -0.006 +/- 0.003 | 1.026 +/- 0.001 |
| 50-75% | 564 | 4.14 | 0.085 +/- 0.006 | 0.994 +/- 0.001 |
| 75-90% | 339 | 5.41 | 0.167 +/- 0.008 | 0.979 +/- 0.001 |
| Top 10% | 226 | 8.41 | 0.257 +/- 0.010 | 0.975 +/- 0.001 |

### Signal concentration

| Bin | % of perturbations | % of total signal (sum of squared L2 norms) |
|-----|--------------------|---------------------------------------------|
| Bottom 50% | 50% | ~22.5% |
| 50-75% | 25% | ~21% |
| 75-90% | 15% | ~21% |
| Top 10% | 10% | **~35%** |

### Interpretation

The effect sizes are not actually tiny (L2 norms range 3-25), but there is a clear gradient: cosine similarity for Mean Baseline goes from ~0.00 (bottom 50%) to 0.19-0.26 (top 10%). The top 10% of perturbations hold ~35% of total signal. However, even the strongest perturbations are poorly predicted (cosine 0.19-0.26), meaning the problem is not purely signal dilution — **models cannot generalize across perturbations** in this cell type, regardless of effect size.

## 12. Modality ablation: Perturb-seq only vs all modalities (2026-04-06)

Tested whether adding non-Perturb-seq modalities (ESM, BioGPT, CellProfiler, StringDB, DepMap CRISPR) improves predictions for CatBoost, TabICL, and PRESAGE.

**W&B project**: `cd4gw_plus_topmod`
**Results directory**: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/cd4gw_plus_topmod/`

### New configs

- PRESAGE: `presage_cd4_gw_d{1,2}_topmod_perturbseq` (new model configs with all 11 modalities)
- TabICL/CatBoost: same configs with `logger.project=cd4gw_plus_topmod` override (modality configs already updated in-place)

### Submission

```bash
# PRESAGE (new configs, project baked in)
$PYTHON $TRAIN --config-name presage_cd4_gw_d1_topmod_perturbseq --multirun launcher=slurm $SPLITS
$PYTHON $TRAIN --config-name presage_cd4_gw_d2_topmod_perturbseq --multirun launcher=slurm $SPLITS

# TabICL & CatBoost (override project on CLI)
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d{1,2}_perturbseq --multirun launcher=slurm $SPLITS logger.project=cd4gw_plus_topmod
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d{1,2}_perturbseq --multirun launcher=slurm $SPLITS logger.project=cd4gw_plus_topmod
```

**Total: 30 jobs** (3 models × 2 donors × 5 folds).

### Completion status

| Model | d1 folds | d2 folds |
|-------|----------|----------|
| CatBoost (+all mod) | 5/5 | 5/5 |
| TabICL (+all mod) | 5/5 | 5/5 |
| PRESAGE (+all mod) | 5/5 | 5/5 |

### Results — Perturb-seq only vs all modalities (mean +/- std across folds)

| Metric | Model | Perturb-seq only | +All modalities | Delta |
|--------|-------|-----------------|-----------------|-------|
| **Relative MSE DE** | CatBoost | 0.932 +/- 0.013 | 0.946 +/- 0.011 | +0.014 (worse) |
| | TabICL | 0.828 +/- 0.056 | 0.834 +/- 0.063 | +0.006 (worse) |
| | PRESAGE | 0.980 +/- 0.010 | 0.979 +/- 0.011 | -0.001 (~same) |
| **Cosine Sim DE** | CatBoost | 0.076 +/- 0.018 | 0.068 +/- 0.021 | -0.008 (worse) |
| | TabICL | 0.262 +/- 0.069 | 0.265 +/- 0.068 | +0.003 (~same) |
| | PRESAGE | -0.123 +/- 0.093 | -0.117 +/- 0.097 | +0.006 (~same) |
| **AUROC** | CatBoost | 0.531 +/- 0.008 | 0.532 +/- 0.007 | ~same |
| | TabICL | 0.564 +/- 0.021 | 0.565 +/- 0.018 | ~same |
| | PRESAGE | 0.507 +/- 0.008 | 0.508 +/- 0.009 | ~same |
| **Recall@10** | CatBoost | 0.012 +/- 0.002 | 0.010 +/- 0.002 | -0.002 (worse) |
| | TabICL | 0.078 +/- 0.009 | 0.090 +/- 0.011 | +0.012 (better) |
| | PRESAGE | 0.017 +/- 0.001 | 0.017 +/- 0.001 | ~same |

### Interpretation

Adding ESM, BioGPT, CellProfiler, StringDB, and DepMap CRISPR modalities makes **essentially no difference** across all three models. CatBoost slightly worsens, TabICL is unchanged (except a small Recall@10 gain), and PRESAGE shows negligible movement (cosine -0.123 → -0.117). This is consistent with the v5 Jurkat modality selection findings: non-Perturb-seq modalities add noise rather than signal for perturbation prediction. The fundamental bottleneck is not insufficient prior information but inability to generalize across perturbations in this cell type.

## 13. Cross-donor prediction: train D1/D2, predict D3 (2026-04-14)

Tests whether models can predict perturbation effects in a held-out donor (D3) when trained on a different donor (D1 or D2) from the same genome-wide screen.

**W&B project**: `cd4gw_crossdonor`

### Design

- **Perturbation intersection**: D1 ∩ D2 ∩ D3 = 9,281 shared perturbation genes (CTRL included as a real perturbation)
- **Gene set**: union of top 3,000 HVG (by logFC variance, pooled across donors) + perturbation intersection genes in var_names = **9,781 genes**
- **Splits**: 5 random seeds, 60/20/20 train/val/test from the intersection perturbations
- **Cross-donor merge**: datamodule-level — loads train donor h5ad for train/val rows, swaps in D3 rows for test perturbations at runtime (`test_data_file_path` parameter). No suffix hacks, no merged h5ads. Models require zero code changes.
- **DEGs**: from D3 (test donor) for evaluation
- **Co-expression embedding**: enabled for CatBoost, TabICL, TabPFN (`use_coexpression_embedding=true`) — computes gene co-expression PCA from training data, ensures 100% perturbation coverage in modality features

### Processing

**Script**: `scripts/process_cd4_gw_crossdonor.py`

From raw pseudobulk (`GWCD4i.pseudobulk_merged.h5ad`):
1. Process each donor (D1, D2, D3) independently: aggregate guides → genes, compute logFC(Stim48hr vs Rest)
2. Compute perturbation intersection D1 ∩ D2 ∩ D3
3. Select gene set: union(top 3k HVG, intersection perturbation genes)
4. Filter each donor's adata to intersection perturbations + gene set
5. Save per-donor h5ads, split JSONs, DEGs

Output structure:
- Train h5ad: `.../presage/data/cd4_gw_{d1,d2}_pred_d3/perturb_processed.h5ad`
- Test h5ad (D3): `.../presage/data/cd4_gw_{d1,d2}_pred_d3_test/perturb_processed.h5ad`
- Splits: `.../presage/splits/cd4_gw_{d1,d2}_pred_d3_random_splits/seed_{0..4}.json`
- DEGs: `.../presage/data/cd4_gw_{d1,d2}_pred_d3_test/degs/merged.degs.json`

### Data summary

| Dataset | Train donor shape | D3 test shape | Perturbation intersection | Gene set |
|---------|-------------------|---------------|---------------------------|----------|
| cd4_gw_d1_pred_d3 | (9282, 9781) | (9282, 9781) | 9,281 | 9,781 |
| cd4_gw_d2_pred_d3 | (9282, 9781) | (9282, 9781) | 9,281 | 9,781 |

Per fold: train=5,569, val=1,856, test=1,857

### Models

Same 7 models as within-donor benchmark. Reuses existing top-level configs with CLI overrides:
- `data.dataset=cd4_gw_{d1,d2}_pred_d3` (resolves data/split paths via template)
- `data.test_data_file_path=...` (D3 h5ad for test rows)
- `data.degs_cache_dir=...` (D3 DEGs)
- `model.use_coexpression_embedding=true` (CatBoost, TabICL, TabPFN only)
- `hydra.launcher.name=cd4gw_{model}_{d1,d2}d3` (descriptive SLURM job names)

### Submission

```bash
bash scripts/submit_cd4_gw_crossdonor.sh
```

**Total: 70 SLURM jobs** (7 models × 2 training donors × 5 folds).

### Implementation notes

1. **Datamodule cross-donor merge** (`src/ops_multi_modal/datamodules/presage.py`): new `test_data_file_path` parameter. When set, `setup()` loads both h5ads, reads the split JSON to identify test perturbations, and replaces main adata rows with test adata rows. All models see one merged adata — zero model code changes needed. Defaults to `null` for existing configs (no behavior change).

2. **Co-expression embedding** (`src/ops_multi_modal/models/transcriptomics/tabicl_multiview.py`): new `use_coexpression_embedding` parameter on TabICL/CatBoost (TabPFN inherits). Computes gene-gene co-expression PCA from training logFC data and adds it as an additional modality feature map. Ensures every perturbation has at least one modality feature (100% coverage), analogous to PRESAGE's internal gene co-expression graph.

3. **No suffix, no augmented pickles**: test perturbation names are identical to gene names, so original modality pickles work directly. The `__d3` suffix approach is superseded.

### Results

*Pending — jobs submitted 2026-04-14.*

### Job status (2026-04-16)

#### CD4GW cross-donor jobs

| Job Array | Name | State | Notes |
|-----------|------|-------|-------|
| 31000921_0 | presage_d1d3 | **TIMEOUT** | Hit 24h wall time |
| 31000921_1 | presage_d1d3 | **TIMEOUT** | Hit 24h wall time |
| 31000921_2 | presage_d1d3 | COMPLETED | 23h58m (barely made it) |
| 31000921_3 | presage_d1d3 | **TIMEOUT** | Hit 24h wall time |
| 31000921_4 | presage_d1d3 | **TIMEOUT** | Hit 24h wall time |
| 31004920_0-4 | catboost_d2d3 | COMPLETED | 2–34h |
| 31004921_0-4 | presage_d2d3 | COMPLETED | 25–28h (36h limit) |
| 31004924_0 | tabpfn_d1d3 | **RUNNING** | 35h41m / 36h limit — at risk |
| 31004924_1-4 | tabpfn_d1d3 | COMPLETED | 4–12h |

**Action needed**: Resubmit presage_d1d3 splits 0,1,3,4 with 36h wall time (matching d2d3).

#### OpenProblems HVG2k non-sweep jobs

| Job | Name | State | Notes |
|-----|------|-------|-------|
| 31011355 | tabpfn_ot_hvg2k_Donor_1 | **RUNNING** | 21h32m / 24h — at risk |
| 31011356 | tabpfn_ot_hvg2k_Donor_2 | **FAILED** | Exit code 11 (segfault) at 20h39m |
| 31011357 | tabpfn_ot_hvg2k_Donor_3 | **RUNNING** | 21h32m / 24h — at risk |
| 31011358 | tabpfn_nn_hvg2k_Donor_1 | **RUNNING** | 21h32m / 24h — at risk |
| 31011359 | tabpfn_nn_hvg2k_Donor_2 | COMPLETED | 8h48m |
| 31011360 | tabpfn_nn_hvg2k_Donor_3 | COMPLETED | 8h22m |

#### OpenProblems HVG2k context sweep (all COMPLETED)

| Model | Jobs | Runtime range |
|-------|------|---------------|
| TabICL (OT) | 12/12 done | 7–93 min |
| CatBoost (OT) | 12/12 done | 2–5 min |
| TabPFN (OT) | 12/12 done | 3–18h |
| STACK | 12/12 done | 54–76 min |
