# Plan: Submit all models on CD4 GW T cell dataset

## Context
The CD4 GW T cell dataset (2 donors: d1, d2) has been processed and some configs exist, but several models are missing configs. We need to create the missing configs and submit all models via Hydra + submitit_slurm.

## Inventory: What exists vs what's missing

### Existing configs (ready to submit)
- `presage_cd4_gw_d1_perturbseq.yaml` / `d2` — PRESAGE +perturbseq
- `tabicl_multiview_cd4_gw_d1_perturbseq.yaml` / `d2` — TabICL +perturbseq
- `mean_baseline_cd4_gw_d1.yaml` / `d2` — Mean baseline
- `bootstrap_error_cd4_gw_d1.yaml` / `d2` — Bootstrap error

### Missing configs to create (10 files)

#### 1. scGPT — top-level + model configs (4 files)
- `experiments/configs/model/transcriptomics/scgpt/cd4_gw_d1.yaml` — inherit from base, **batch_size: 16** (reduced for genome-wide OOM)
- `experiments/configs/model/transcriptomics/scgpt/cd4_gw_d2.yaml` — same
- `experiments/configs/scgpt_cd4_gw_d1.yaml` — top-level, pattern from `scgpt_replogle_k562_gw.yaml`
- `experiments/configs/scgpt_cd4_gw_d2.yaml` — same

#### 2. scLAMBDA — top-level + model configs (4 files)
- `experiments/configs/model/transcriptomics/sclambda/cd4_gw_d1.yaml` — inherit from base, batch_size: 256, ctrl_size: 5000
- `experiments/configs/model/transcriptomics/sclambda/cd4_gw_d2.yaml` — same
- `experiments/configs/sclambda_cd4_gw_d1.yaml` — top-level, pattern from `sclambda_replogle_k562_gw.yaml`
- `experiments/configs/sclambda_cd4_gw_d2.yaml` — same

#### 3. CatBoost +perturbseq — top-level only (2 files)
- `experiments/configs/catboost_topmod_cd4_gw_d1_perturbseq.yaml` — pattern from `catboost_topmod_k562_gw_perturbseq.yaml`, modality: `top_plus_perturbseq_cd4_gw_d1`
- `experiments/configs/catboost_topmod_cd4_gw_d2_perturbseq.yaml` — modality: `top_plus_perturbseq_cd4_gw_d2`

**Not creating** (per user choice): PRESAGE base (non-perturbseq), CatBoost base (non-perturbseq)

## Template patterns for new configs

### scGPT model config (`scgpt/cd4_gw_d1.yaml`)
```yaml
defaults:
  - /model/transcriptomics/scgpt/base@_here_

batch_size: 16
```

### scLAMBDA model config (`sclambda/cd4_gw_d1.yaml`)
```yaml
defaults:
  - /model/transcriptomics/sclambda/base@_here_

batch_size: 256
ctrl_size: 5000
```

### scGPT top-level (`scgpt_cd4_gw_d1.yaml`)
```yaml
# scGPT on cd4_gw_d1
# @package _global_

defaults:
  - data: transcriptomics/presage/cd4_gw_d1
  - model: transcriptomics/scgpt/cd4_gw_d1
  - datamodule: presage
  - logger: presage_wandb
  - launcher: default
  - _self_

seed: 42
mode: train_and_eval
```

### scLAMBDA top-level (`sclambda_cd4_gw_d1.yaml`)
```yaml
# scLAMBDA on cd4_gw_d1
# @package _global_

defaults:
  - data: transcriptomics/presage/cd4_gw_d1
  - model: transcriptomics/sclambda/cd4_gw_d1
  - datamodule: presage
  - logger: presage_wandb
  - launcher: default
  - _self_

seed: 42
mode: train_and_eval
```

### CatBoost +perturbseq top-level (`catboost_topmod_cd4_gw_d1_perturbseq.yaml`)
```yaml
# @package _global_
defaults:
  - data: transcriptomics/presage/cd4_gw_d1
  - model: transcriptomics/catboost_multiview_base
  - modality: top_plus_perturbseq_cd4_gw_d1
  - datamodule: presage
  - logger: tabicl_wandb
  - launcher: default
  - _self_

seed: 42
mode: train_and_eval

model:
  pct_train: 1.0

logger:
  project: catboost_perturb_seq

hydra:
  run:
    dir: /hpc/projects/icd.fast.ops/multpert/gexp_pred_results/${logger.project}/${now:%Y-%m-%d}/${now:%H-%M-%S}
  sweep:
    dir: /hpc/projects/icd.fast.ops/multpert/gexp_pred_results/${logger.project}/${now:%Y-%m-%d}/${now:%H-%M-%S}
    subdir: ${hydra.job.num}
```

## Submission script (`scripts/submit_cd4_gw_all.sh`)

```bash
#!/bin/bash
set -euo pipefail

PYTHON=/hpc/mydata/giovanni.palla/venv/py312/bin/python
TRAIN=experiments/scripts/train.py
SPLITS="data.split_id=0,1,2,3,4"

# Baselines (4 submissions, 20 jobs)
$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d1 --multirun launcher=slurm $SPLITS &
$PYTHON $TRAIN --config-name mean_baseline_cd4_gw_d2 --multirun launcher=slurm $SPLITS &
$PYTHON $TRAIN --config-name bootstrap_error_cd4_gw_d1 --multirun launcher=slurm $SPLITS &
$PYTHON $TRAIN --config-name bootstrap_error_cd4_gw_d2 --multirun launcher=slurm $SPLITS &
wait

# PRESAGE +perturbseq (2 submissions, 10 jobs)
$PYTHON $TRAIN --config-name presage_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS &
$PYTHON $TRAIN --config-name presage_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS &
wait

# scLAMBDA (2 submissions, 10 jobs)
$PYTHON $TRAIN --config-name sclambda_cd4_gw_d1 --multirun launcher=slurm $SPLITS &
$PYTHON $TRAIN --config-name sclambda_cd4_gw_d2 --multirun launcher=slurm $SPLITS &
wait

# scGPT (2 submissions, 10 jobs — 256GB memory, batch_size 16 in config)
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d1 --multirun launcher=slurm $SPLITS hydra.launcher.mem_gb=256 &
$PYTHON $TRAIN --config-name scgpt_cd4_gw_d2 --multirun launcher=slurm $SPLITS hydra.launcher.mem_gb=256 &
wait

# TabICL +perturbseq (2 submissions, 10 jobs)
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS &
$PYTHON $TRAIN --config-name tabicl_multiview_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS &
wait

# CatBoost +perturbseq (2 submissions, 10 jobs)
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d1_perturbseq --multirun launcher=slurm $SPLITS &
$PYTHON $TRAIN --config-name catboost_topmod_cd4_gw_d2_perturbseq --multirun launcher=slurm $SPLITS &
wait
```

## Memory considerations (from LEARNINGS.md)
- **Default**: 128GB (SLURM launcher config)
- **scGPT**: 256GB + batch_size 16 (genome-wide OOM risk)
- **All others**: 128GB sufficient
- Use `/bin/bash` not zsh (LEARNINGS.md: zsh expands `~` in Hydra overrides)

## Verification
1. Dry-run one config: `$PYTHON $TRAIN --config-name scgpt_cd4_gw_d1 --cfg job`
2. After submission: `squeue -u $USER`
3. Check output dirs: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/`
