# Experiments

Hydra configs and training entrypoints for `ops_multi_modal`.

## Entry Point

Use:

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py ...
```

## Common Configs

- Top-level defaults: `experiments/configs/config.yaml`
- Transcriptomics baseline: `--config-name gexp`
- PRESAGE presets:
  - `--config-name presage`
  - `--config-name presage_cellxstate`
  - `--config-name presage_perturb_multimodal`
  - `--config-name presage_replogle_k562_essential`
  - `--config-name presage_replogle_k562_essential_unfiltered`
  - `--config-name presage_replogle_rpe1_essential`
  - `--config-name presage_replogle_rpe1_essential_unfiltered`
  - `--config-name presage_nadig_jurkat`
  - `--config-name presage_nadig_hepg2`

## Quick Start

### Transcriptomics baseline (`gexp`)

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name gexp
```

### PRESAGE baseline

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage model.max_epochs=1
```

### PRESAGE Cellxstate variant

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_cellxstate model.max_epochs=1
```

### PRESAGE perturb_multimodal variant

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_perturb_multimodal model.max_epochs=1
```

### PRESAGE paper datasets

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_replogle_k562_essential model.max_epochs=1
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_replogle_k562_essential_unfiltered model.max_epochs=1
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_replogle_rpe1_essential model.max_epochs=1
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_replogle_rpe1_essential_unfiltered model.max_epochs=1
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_nadig_jurkat model.max_epochs=1
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_nadig_hepg2 model.max_epochs=1
```

### TabICL multiview

Single-fold local run on Cellxstate:

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name tabicl_multiview_cellxstate data.split_id=0
```

Single-fold local run on Jurkat:

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name tabicl_multiview_cellxstate data=transcriptomics/presage/nadig_jurkat data.split_id=0
```

Single-fold local run on perturb_multimodal:

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name tabicl_multiview_perturb_multimodal data.split_id=0
```

Equivalent data override using the Cellxstate top-level TabICL config:

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name tabicl_multiview_cellxstate data=transcriptomics/perturb_multimodal data.split_id=0
```

Slurm Submitit multirun across Cellxstate folds:

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name tabicl_multiview_cellxstate --multirun launcher=slurm data.split_id=0,1,2,3,4
```

Slurm Submitit multirun across Jurkat folds:

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name tabicl_multiview_cellxstate --multirun launcher=slurm data=transcriptomics/presage/nadig_jurkat data.split_id=0,1,2,3,4
```

Notes:
- Jurkat currently uses the same top-level config name (`tabicl_multiview_cellxstate`) with a `data=transcriptomics/presage/nadig_jurkat` override.
- perturb_multimodal data config path is `transcriptomics/perturb_multimodal` (not under `transcriptomics/presage/`).
- perturb_multimodal also has its own top-level TabICL config: `tabicl_multiview_perturb_multimodal`.
- Use `model.x_pca_n_components` and `model.y_pca_n_components` to control TabICL PCA dimensions.
- Fusion weighting is controlled by `model.fusion_weighting_mode`:
  - `global` (default): fixed modality weights are learned on validation and reused on test.
  - `variance_modulated`: val-learned calibration is combined with test-time predicted variance per perturbation.
- Example override for variance-aware modulation:
  - `model.fusion_weighting_mode=variance_modulated`

Enable W&B logging with:

```bash
logger.enabled=true
```

### Slurm sweep across folds (Submitit)

Project Slurm defaults are defined in:
`experiments/configs/launcher/slurm.yaml`

Run across all Cellxstate folds with:

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_cellxstate --multirun launcher=slurm data.split_id=0,1,2,3,4
```

Run across all Jurkat folds with:

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_nadig_jurkat --multirun launcher=slurm data.split_id=0,1,2,3,4
```

### Cellxstate single-view comparison (OPS embeddings, 3 models × 2 splits × 5 folds)

Default splits (`fold_splits.json`):

```bash
# CatBoost — default splits
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name catboost_multiview_cellxstate --multirun launcher=slurm data.split_id=0,1,2,3,4

# TabICL — default splits
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name tabicl_multiview_cellxstate --multirun launcher=slurm data.split_id=0,1,2,3,4

# PRESAGE — default splits
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_cellxstate --multirun launcher=slurm data.split_id=0,1,2,3,4
```

Random splits (`fold_splits_random.json`):

```bash
# CatBoost — random splits
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name catboost_multiview_cellxstate --multirun launcher=slurm data.split_id=0,1,2,3,4 data.split_json_path=/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits_random.json

# TabICL — random splits
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name tabicl_multiview_cellxstate --multirun launcher=slurm data.split_id=0,1,2,3,4 data.split_json_path=/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits_random.json

# PRESAGE — random splits
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_cellxstate --multirun launcher=slurm data.split_id=0,1,2,3,4 data.split_json_path=/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits_random.json
```

```
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_multiview_cellxstate --multirun launcher=slurm \
  modality=cellprofiler_phase,dinov3_phase,dinov3_allmarkers \
  data.split_id=0,1,2,3,4 \
  data.split_json_path=/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits.json,/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits_random.json

/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name catboost_multiview_cellxstate --multirun launcher=slurm \
  modality=cellprofiler_phase,dinov3_phase,dinov3_allmarkers \
  data.split_id=0,1,2,3,4 \
  data.split_json_path=/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits.json,/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits_random.json

/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name presage_cellxstate --multirun launcher=slurm \
  modality=cellprofiler_phase,dinov3_phase,dinov3_allmarkers \
  data.split_id=0,1,2,3,4 \
  data.split_json_path=/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits.json,/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits_random.json

/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name presage_cellxstate --multirun launcher=slurm \
  modality=all_embeddings \
  data.split_id=0,1,2,3,4 \
  logger.project=cellxstate_comparison_presage_all \
  data.split_json_path=/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits.json,/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits_random.json

/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_multiview_cellxstate --multirun launcher=slurm \
  modality=all_embeddings \
  data.split_id=0,1,2,3,4 \
  logger.project=cellxstate_comparison_tabicl_all \
  data.split_json_path=/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits.json,/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits_random.json

for cfg in presage_replogle_k562_essential_unfiltered presage_replogle_k562_gw presage_replogle_rpe1_essential_unfiltered presage_nadig_jurkat presage_nadig_hepg2; do /hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name $cfg --multirun launcher=slurm +modality=all_embeddings_presage data.split_id=0,1,2,3,4 logger.project=presage_reproducible5 & done; wait

for cfg in presage_replogle_k562_gw; do /hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name $cfg --multirun launcher=slurm hydra.launcher.mem_gb=512 +modality=all_embeddings_presage data.split_id=0,1,2,3,4 logger.project=presage_reproducible5 & done; wait

for cfg in tabicl_multiview_nadig_hepg2 tabicl_multiview_replogle_rpe1_essential_unfiltered tabicl_multiview_replogle_k562_essential_unfiltered; do
  /hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
    --config-name $cfg --multirun launcher=slurm modality=fine_tuning data.split_id=0,1,2,3,4 &
done; wait

/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_finetuned_nadig_jurkat --multirun launcher=slurm \
  modality=fine_tuning data.split_id=0,1,2,3,4 \
  model.context_fraction=0.3,0.5


/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_finetuned_nadig_jurkat --multirun launcher=slurm \
  modality=fine_tuning data.split_id=0,1,2,3,4 \
  model.kl_weight=0.5,1.0


/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_finetuned_nadig_jurkat --multirun launcher=slurm \
  modality=fine_tuning data.split_id=0,1,2,3,4 \
  model.use_context_only=true
```

### TabICL multiview + Perturb-seq cross-dataset (5 datasets × 5 folds = 25 jobs)

Each dataset uses top-7 modalities + pseudobulk from held-out Perturb-seq datasets
(same cell line excluded to prevent leakage). W&B project: `tabicl-presage-perturb-seq`.

Single-fold test run (hepg2):

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_multiview_nadig_hepg2_perturbseq \
  hydra/launcher=submitit_slurm \
  hydra.launcher.timeout_min=60 \
  hydra.launcher.mem_gb=128 \
  data.split_id=0
```

Full sweep (25 SLURM jobs):

```bash
SLURM="hydra/launcher=submitit_slurm hydra.launcher.timeout_min=120"

# hepg2, jurkat, k562_essential, rpe1_essential (128GB each)
for cfg in tabicl_multiview_nadig_hepg2_perturbseq \
           tabicl_multiview_nadig_jurkat_perturbseq \
           tabicl_multiview_replogle_k562_essential_unfiltered_perturbseq \
           tabicl_multiview_replogle_rpe1_essential_unfiltered_perturbseq; do
  /hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
    --config-name $cfg --multirun $SLURM \
    hydra.launcher.mem_gb=128 data.split_id=0,1,2,3,4
done

# k562_gw (512GB — requires high memory)
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_multiview_replogle_k562_gw_perturbseq \
  --multirun $SLURM \
  hydra.launcher.mem_gb=512 data.split_id=0,1,2,3,4
```

Modality configs (`experiments/configs/modality/top_plus_perturbseq_*.yaml`):

| Config | Perturbseq sources | Total modalities |
|--------|-------------------|-----------------|
| `top_plus_perturbseq_hepg2` | k562_gw, k562_essential, rpe1_essential, jurkat | 11 |
| `top_plus_perturbseq_jurkat` | k562_gw, k562_essential, rpe1_essential, hepg2 | 11 |
| `top_plus_perturbseq_k562_essential` | rpe1_essential, hepg2, jurkat | 10 |
| `top_plus_perturbseq_k562_gw` | rpe1_essential, hepg2, jurkat | 10 |
| `top_plus_perturbseq_rpe1_essential` | k562_gw, k562_essential, hepg2, jurkat | 11 |

## Notes

- `eval_only` classifier evaluation expects precomputed representations at:
  `data.output_dir/representations/latent_representations.h5ad`
- Vision model configs under `experiments/configs/model/vision/` are placeholders and
  currently reference unimplemented classes.

## PRESAGE Evaluation Metrics (Brief)

PRESAGE evaluator computes many metrics and writes all of them to:
- `logs/presage_val_metrics.json` (`summary` + `raw`)
- `logs/presage_test_metrics.json` (`summary` + `raw`)

Key naming conventions:
- `..._de`: metric on top-k DE genes per perturbation.
- `..._unionde`: metric on the union of top-k DE genes across perturbations.
- `..._ntcmean`: cosine computed without training-mean perturbation subtraction
  (control-centered baseline variant).

Paper-style metrics used in main W&B `val/*` / `test/*` now include:
- `paper_relative_mse_top20_de`
- `paper_relative_mse_top20_unionde`
- `paper_relative_mse_top200_de`
- `paper_relative_mse_top200_unionde`
- `paper_cosine_top20_de`
- `paper_cosine_top20_unionde`
- `paper_cosine_top200_de`
- `paper_cosine_top200_unionde`

W&B logging behavior:
- Main summary metrics are always logged under `val/*` and `test/*`.
- Full evaluator metrics are also logged under `val_raw/*` and `test_raw/*`
  when `model.log_raw_eval_metrics=true` (default is enabled in current PRESAGE config).
