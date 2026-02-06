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

### Local Execution (Using gexp.yaml)

```bash
python experiments/scripts/train.py --config-name gexp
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

## Configuration Reference

### Data Config Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data_path` | Path to .h5ad file | - |
| `output_dir` | Output directory | - |
| `n_cells` | Subsample to N cells (null = all) | null |
| `perturbation_key` | Label column in .obs | "Perturbation" |
| `context_key` | Context column(s) in .obs | null |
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
