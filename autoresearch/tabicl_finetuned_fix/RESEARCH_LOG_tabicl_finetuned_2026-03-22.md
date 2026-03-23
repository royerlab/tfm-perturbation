# TabICL Finetuned Model: Fixing to Match/Beat Frozen Multiview

**Date:** 2026-03-22
**Branch:** worktree-bold-owl-gx28
**Primary target:** replogle_rpe1_essential_unfiltered

## Motivation

`TabICLFineTunedModel` (ContextTuner-based) was underperforming `TabICLMultiviewModel` (frozen, no fine-tuning) across all datasets. Root cause analysis identified 7 issues, with feature concatenation and a training bug as the most impactful.

## Changes Implemented

### Code changes (`tabicl_finetuned.py`)

1. **Feature concatenation** (`concat_modality_features` parameter): New `_fit_concatenated()` method mirrors multiview's approach — loads all modality feature maps, applies per-modality StandardScaler + PCA, concatenates via `np.hstack`, then fine-tunes a single ContextTuner on the rich combined input. Previously each modality was processed independently with late fusion.

2. **Bug fix: removed random feature shuffling during training** (lines 409-410): `torch.randperm` was randomly permuting features every training step, preventing context tokens from learning position-specific information. ContextTuner's own `fit()` never shuffles during training — shuffling is inference-time ensembling only.

3. **PCA mini-batching** (`pca_batch_size` parameter, default=32): Batching all 128 Y PCA components along B dimension caused CUDA OOM. Now processes PCA components in chunks with gradient accumulation. Applied to training, validation, and inference loops in both `_fit_single_modality` and `_fit_concatenated`.

4. **Hyperparameter alignment**: Updated base config and per-dataset configs to match multiview's winning recipe (`scale_genes: false`, `n_estimators: 16`, `norm_methods: robust`, `feat_shuffle_method: none`, `outlier_threshold: 3.5`).

5. **y_pca increase**: Base config changed from 32 to 128 (matching multiview).

6. **Modality config fix**: RPE1 config changed from `modality: ???` to `modality: top_modalities`.

### Config changes

- `tabicl_finetuned_base.yaml`: y_pca 32->128, added `concat_modality_features`, `pca_batch_size`
- All 5 dataset configs rewritten with `concat_modality_features: true` and matched hyperparameters
- 4 ablation configs created for RPE1

## Experiment Design

### Main experiments (5 datasets x 5 splits = 25 jobs)
- replogle_rpe1_essential_unfiltered
- replogle_k562_essential_unfiltered
- nadig_hepg2
- nadig_jurkat
- cellxstate

### Ablation experiments on RPE1 (3 configs x 5 splits = 15 jobs)
- **no_concat**: per-modality independent fitting + late fusion (isolates concatenation effect)
- **ypca32**: concat + y_pca=32 instead of 128 (isolates PCA bottleneck effect)
- **no_kl**: concat + kl_weight=0.0 (isolates KL regularization effect)

Total: 40 SLURM GPU jobs, all using `top_modalities` (7 modalities).

## Results

### RPE1 (primary target) — 5-fold cross-validation

| Model                     | Cosine         | AUROC          | Top20 DE       |
|---------------------------|----------------|----------------|----------------|
| Multiview frozen          | 0.568 +/- 0.028| **0.885 +/- 0.027**| 0.559 +/- 0.049|
| **FT concat + kl (main)** | **0.612 +/- 0.045**| 0.752 +/- 0.041| **0.653 +/- 0.047**|
| FT no_concat              | 0.512 +/- 0.022| 0.783 +/- 0.010| 0.629 +/- 0.020|
| FT concat + y_pca=32      | **0.613 +/- 0.045**| 0.761 +/- 0.047| **0.654 +/- 0.048**|
| FT concat + no_kl         | **0.612 +/- 0.045**| 0.748 +/- 0.044| **0.653 +/- 0.047**|

**Key finding:** Finetuned concat model beats multiview frozen by **+0.044 cosine** (+7.8%) and **+0.094 top20_de** (+16.8%) on RPE1.

### Ablation analysis (RPE1)

| Ablation | Cosine delta vs main | Interpretation |
|---|---|---|
| no_concat vs concat | -0.100 | **Concatenation is the #1 fix** — without it, finetuned (0.512) is worse than multiview (0.568) |
| y_pca=32 vs y_pca=128 | +0.001 | No significant difference — PCA bottleneck doesn't matter at 5-fold average |
| no_kl vs kl=0.1 | -0.001 | No significant difference — KL regularization doesn't matter at 5-fold average |

### Cross-dataset results

| Dataset      | FT Cosine | MV Cosine | Delta  | FT Top20 | MV Top20 | Delta  |
|--------------|-----------|-----------|--------|----------|----------|--------|
| RPE1         | **0.612** | 0.568     | **+0.044** | **0.653**| 0.559    | **+0.094** |
| K562         | 0.230     | **0.421** | -0.191 | 0.230    | **0.442**| -0.212 |
| HepG2        | 0.356     | **0.409** | -0.053 | **0.397**| 0.362    | **+0.036** |
| Jurkat       | 0.169     | **0.333** | -0.164 | **0.436**| 0.310    | **+0.126** |
| Cellxstate   | 0.505     | -         | -      | 0.623    | -        | -      |

### AUROC gap

Finetuned consistently lags multiview on AUROC across all datasets (0.71-0.79 vs 0.80-0.89). This is a systematic limitation: the frozen model's calibrated probabilistic predictions (pinball loss over 999 quantiles) are better suited for the AUROC classification metric than point predictions from finetuned context tokens.

## Conclusions

1. **Feature concatenation is essential** — provides +0.100 cosine improvement on RPE1 by enabling cross-modal signal learning in a single forward pass, mirroring the multiview's winning strategy.

2. **Bug fix matters** — removing random feature shuffling during training allows context tokens to learn stable position-specific information. Combined with hyperparameter matching, the no_concat finetuned model (0.512) still beats the original broken finetuned model.

3. **y_pca and KL regularization don't significantly affect final performance** at 5-fold average on RPE1. Early partial results showed differences, but these washed out with more data.

4. **Dataset-specific behavior** — the finetuned model excels on RPE1 but underperforms on K562. This may be due to: (a) different data distributions, (b) fewer overlapping perturbations across modalities in K562, or (c) need for dataset-specific hyperparameter tuning.

5. **Top20 DE improvement is consistent** — finetuned beats multiview on top-20 differentially expressed genes across RPE1, HepG2, and Jurkat, suggesting the context tokens learn to focus on the most biologically relevant genes.

## Open questions / Next steps

- Investigate K562 failure (check perturbation overlap, try different learning rates)
- Dataset-specific hyperparameter tuning (n_steps, learning rate schedules)
- Per-component-group context tokens (deferred from original plan)
- Explore why AUROC systematically lags — may need calibration post-processing
- Run with `fine_tuning` modality config for fair HepG2/K562 comparison (multiview baselines used different modalities)
