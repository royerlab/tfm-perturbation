# Experiments

This folder contains Hydra configurations and scripts for running benchmarks.

## Directory Structure

```
experiments/
├── configs/
│   ├── config.yaml          # Main config with defaults
│   ├── data/                 # Data configurations
│   │   ├── default.yaml      # Base data config
│   │   ├── cropseq.yaml      # CROP-seq full dataset
│   │   └── cropseq_test.yaml # CROP-seq small test subset
│   ├── model/                # Model configurations
│   │   └── transcriptomics/
│   │       ├── scvi.yaml     # scVI full config
│   │       └── scvi_test.yaml # scVI small test config
│   ├── evaluation/           # Evaluation configurations
│   │   └── default.yaml      # LR + k-NN evaluation
│   └── launcher/             # Launcher configurations
│       ├── default.yaml      # Local execution
│       └── slurm.yaml        # SLURM parameters (reference)
└── scripts/
    └── train.py              # Main training script
```

## Quick Start

### Local Execution (Single Run)

```bash
python experiments/scripts/train.py \
  data=cropseq \
  model=transcriptomics/scvi
```

### Local Execution with Overrides

```bash
python experiments/scripts/train.py \
  data=cropseq \
  model=transcriptomics/scvi \
  model.max_epochs=10 \
  model.n_latent=20 \
  data.n_cells=5000
```

### Local Execution (Test Config)

```bash
python experiments/scripts/train.py \
  data=cropseq_test \
  model=transcriptomics/scvi_test
```

## SLURM Submission

### Single Job on SLURM

```bash
python experiments/scripts/train.py \
  hydra/launcher=submitit_slurm \
  hydra.launcher.timeout_min=120 \
  hydra.launcher.cpus_per_task=8 \
  hydra.launcher.gpus_per_node=1 \
  hydra.launcher.mem_gb=32 \
  hydra.launcher.partition=gpu \
  'hydra.launcher.setup=["source /hpc/mydata/giovanni.palla/venv/py312/bin/activate"]' \
  data=cropseq \
  model=transcriptomics/scvi
```

### Multirun Sweep on SLURM

Use `--multirun` flag and comma-separated values for sweep parameters:

```bash
python experiments/scripts/train.py \
  --multirun \
  hydra/launcher=submitit_slurm \
  hydra.launcher.timeout_min=120 \
  hydra.launcher.cpus_per_task=8 \
  hydra.launcher.gpus_per_node=1 \
  hydra.launcher.mem_gb=32 \
  hydra.launcher.partition=gpu \
  'hydra.launcher.setup=["source /hpc/mydata/giovanni.palla/venv/py312/bin/activate"]' \
  data=cropseq \
  model=transcriptomics/scvi \
  seed=42,43,44
```

### Sweep Over Multiple Parameters

```bash
python experiments/scripts/train.py \
  --multirun \
  hydra/launcher=submitit_slurm \
  hydra.launcher.timeout_min=120 \
  hydra.launcher.partition=gpu \
  'hydra.launcher.setup=["source /hpc/mydata/giovanni.palla/venv/py312/bin/activate"]' \
  data=cropseq \
  model=transcriptomics/scvi \
  model.n_latent=10,20,50 \
  model.n_hidden=64,128,256 \
  seed=42
```

This will submit 9 jobs (3 × 3 grid).

## Local Multirun (Sequential)

For testing sweeps locally without SLURM:

```bash
python experiments/scripts/train.py \
  --multirun \
  data=cropseq_test \
  model=transcriptomics/scvi_test \
  seed=42,43
```

## PRESAGE Experiments

PRESAGE configs use **top-level config files** (`presage_*.yaml`) that compose data, model, datamodule, and logger configs together. The `--config-name` flag selects which top-level config to use.

### Config structure

Each PRESAGE experiment has:
- A **top-level config** (e.g. `configs/presage_nadig_hepg2.yaml`) that composes defaults
- A **data config** (e.g. `configs/data/transcriptomics/presage/nadig_hepg2.yaml`) with dataset paths and splits
- A **model config** (e.g. `configs/model/transcriptomics/presage/nadig_hepg2.yaml`) with hyperparameters

The `*_perturbseq` variants add pseudobulk embeddings from held-out Perturb-seq datasets as additional modality inputs (the "+Perturb-seq" mode from the PRESAGE paper). Each variant inherits from its base dataset model config and adds `modality_pickle_paths` entries, **excluding same-cell-line datasets** to prevent leakage:

| Config | Cell line | Perturbseq priors used |
|--------|-----------|----------------------|
| `replogle_k562_gw_perturbseq` | K562 | rpe1, hepg2, jurkat |
| `replogle_k562_essential_unfiltered_perturbseq` | K562 | rpe1, hepg2, jurkat |
| `replogle_rpe1_essential_unfiltered_perturbseq` | RPE1 | k562_gw, k562_essential, hepg2, jurkat |
| `nadig_hepg2_perturbseq` | HepG2 | k562_gw, k562_essential, rpe1, jurkat |
| `nadig_jurkat_perturbseq` | Jurkat | k562_gw, k562_essential, rpe1, hepg2 |

### Running PRESAGE locally (single fold)

```bash
python experiments/scripts/train.py \
  --config-name presage_nadig_hepg2_perturbseq
```

### Running PRESAGE on SLURM (all 5 folds)

Use `launcher=slurm` (defined in `configs/launcher/slurm.yaml`) with `--multirun`:

```bash
python experiments/scripts/train.py \
  --multirun \
  --config-name presage_nadig_hepg2_perturbseq \
  launcher=slurm \
  logger.project=presage_reproducible_perturbseq \
  data.split_id=0,1,2,3,4
```

For the genome-wide K562 dataset, increase memory to 256GB:

```bash
python experiments/scripts/train.py \
  --multirun \
  --config-name presage_replogle_k562_gw_perturbseq \
  launcher=slurm \
  logger.project=presage_reproducible_perturbseq \
  data.split_id=0,1,2,3,4 \
  hydra.launcher.mem_gb=256
```

### Running all 5 PRESAGE +Perturb-seq datasets (25 jobs total)

```bash
for ds in replogle_k562_essential_unfiltered replogle_rpe1_essential_unfiltered nadig_hepg2 nadig_jurkat; do
  python experiments/scripts/train.py \
    --multirun \
    --config-name presage_${ds}_perturbseq \
    launcher=slurm \
    logger.project=presage_reproducible_perturbseq \
    data.split_id=0,1,2,3,4 &
done


# k562_gw needs more memory
python experiments/scripts/train.py \
  --multirun \
  --config-name presage_replogle_k562_gw_perturbseq \
  launcher=slurm \
  logger.project=presage_reproducible_perturbseq \
  data.split_id=0,1,2,3,4 \
  hydra.launcher.mem_gb=256 &

wait
```

### TabICL Best Recipes (5 datasets × 5 folds = 25 jobs)

Optimized TabICL multiview configs derived from v4 multi-dataset (383 experiments) and v5 jurkat (80 experiments) autoresearch campaigns. W&B project: `tabicl_best_recipes`.

Key overrides vs base defaults (`tabicl_multiview_base.yaml`):

| Parameter | Base Default | Best Recipe |
|-----------|-------------|-------------|
| `scale_genes` | `true` | `false` |
| `tabicl_regressor.n_estimators` | `8` | `16` |
| `tabicl_regressor.norm_methods` | `null` | `robust` |
| `tabicl_regressor.feat_shuffle_method` | `latin` | `none` |
| `tabicl_regressor.outlier_threshold` | `4.0` | `3.5` |

Per-dataset settings:

| Dataset | Modality | Concat | x_pca | y_pca |
|---------|----------|--------|-------|-------|
| nadig_hepg2 | top_modalities (7) | no | 128 (default) | 48 |
| nadig_jurkat | subset_pathway (3) | yes | 64 | 128 (default) |
| replogle_k562_essential | top_modalities (7) | yes | 32 | 128 (default) |
| replogle_k562_gw | top_modalities (7) | yes | 32 | 128 (default) |
| replogle_rpe1_essential | top_modalities (7) | yes | 32 | 128 (default) |

Submit all 25 jobs:

```bash
# hepg2, jurkat, k562_essential, rpe1 (128GB, 5 folds each = 20 jobs)
for cfg in tabicl_multiview_nadig_hepg2 \
           tabicl_multiview_nadig_jurkat \
           tabicl_multiview_replogle_k562_essential_unfiltered \
           tabicl_multiview_replogle_rpe1_essential_unfiltered; do
  /hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
    --multirun --config-name $cfg \
    launcher=slurm data.split_id=0,1,2,3,4
done

# k562_gw (512GB, 5 folds = 5 jobs)
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --multirun --config-name tabicl_multiview_replogle_k562_gw \
  launcher=slurm hydra.launcher.mem_gb=512 data.split_id=0,1,2,3,4
```

Results: `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/tabicl_best_recipes/`


                                                                                                                                        ```bash        
for cfg in catboost_topmod_nadig_jurkat_perturbseq \
           catboost_topmod_nadig_hepg2_perturbseq \
           catboost_topmod_k562_essential_perturbseq \
           catboost_topmod_k562_gw_perturbseq \
           catboost_topmod_rpe1_essential_perturbseq; do
  /hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
    --config-name $cfg --multirun launcher=slurm data.split_id=0,1,2,3,4 &
done
wait
```

```bash
for cfg in presage_nadig_jurkat_topmod_perturbseq \
           presage_nadig_hepg2_topmod_perturbseq \
           presage_k562_essential_topmod_perturbseq \
           presage_k562_gw_topmod_perturbseq \
           presage_rpe1_essential_topmod_perturbseq; do
  /hpc/mydata/giovanni.palla/venv/py312/bin/python \
    experiments/scripts/train.py \
    --config-name $cfg --multirun launcher=slurm data.split_id=0,1,2,3,4 &
done
wait
```

### Verifying config composition

To inspect the resolved config without running:

```bash
python experiments/scripts/train.py \
  --config-name presage_nadig_hepg2_perturbseq \
  --cfg job
```

### Re-running from scratch

The training script skips training if a checkpoint already exists. To force a fresh run, delete the output directory first:

```bash
rm -rf /hpc/projects/icd.fast.ops/multpert/gexp_pred_results/<wandb_project>/<sweep_folder>/
```

## Configuration Reference

### Data Config Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data_path` | Path to .h5ad file | - |
| `output_dir` | Output directory | - |
| `n_cells` | Subsample to N cells (null = all) | null |
| `target_key` | Label column in .obs | "Perturbation" |
| `train_ratio` | Train split ratio | 0.8 |
| `val_ratio` | Validation split ratio | 0.1 |
| `test_ratio` | Test split ratio | 0.1 |

### Model Config Options (scVI)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `n_latent` | Latent dimension | 10 |
| `n_hidden` | Hidden layer size | 128 |
| `n_layers` | Number of layers | 1 |
| `dropout_rate` | Dropout rate | 0.1 |
| `n_top_genes` | HVG selection | 4000 |
| `max_epochs` | Training epochs | 100 |
| `batch_key` | Batch correction column | null |

### SLURM Launcher Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `hydra.launcher.timeout_min` | Job timeout (minutes) | 120 |
| `hydra.launcher.cpus_per_task` | CPUs per job | 8 |
| `hydra.launcher.gpus_per_node` | GPUs per job | 1 |
| `hydra.launcher.mem_gb` | Memory (GB) | 32 |
| `hydra.launcher.partition` | SLURM partition | gpu |
| `hydra.launcher.setup` | Setup commands (list) | - |

## Output Structure

Results are saved to the path specified in `data.output_dir`:

```
{output_dir}/
├── checkpoints/
│   └── scvi_model/       # scVI model checkpoint
└── representations/
    └── latent_representations.h5ad  # Latent embeddings with split labels
```

## Monitoring SLURM Jobs

```bash
# Check job status
squeue -u $USER

# Check job output (replace JOB_ID)
cat experiments/multirun/YYYY-MM-DD/HH-MM-SS/.submitit/JOB_ID_0/*_log.out
```
