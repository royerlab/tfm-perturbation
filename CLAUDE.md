# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`ops_multi_modal` is a benchmarking framework for evaluating unimodal and multimodal representations for perturbation prediction. The project focuses on assessing how well different modeling approaches can predict cellular responses to perturbations using:

- **OPS (Optical Pooled Screens)**: High-content imaging data of pooled perturbation screens
- **CROP-seq**: Single-cell transcriptomics with CRISPR-based perturbations

This work is inspired by the scGeneScope paper ([OpenReview](https://openreview.net/forum?id=918POZbZ50)), which introduced a treatment-matched benchmark for evaluating multi-modal perturbation response modeling.

## Development Commands

### Installation
```bash
pip install -e ".[dev]"
```

### Testing
```bash
pytest                                    # Run all tests
pytest tests/test_file.py::test_func     # Run specific test
pytest --cov=ops_multi_modal             # With coverage
```

### Code Quality
```bash
ruff check src/ experiments/             # Lint
mypy src/                                 # Type check
pre-commit run --all-files               # All hooks
```

### Running Experiments
```bash
# Train scVI model on transcriptomics data
python experiments/scripts/train.py model=transcriptomics/scvi

# Override config values
python experiments/scripts/train.py model=transcriptomics/scvi data.n_cells=1000 model.n_latent=20

# Train only (no evaluation)
python experiments/scripts/train.py model=transcriptomics/scvi mode=train_only
```

## Architecture

### Hydra Configuration System
The project uses Hydra for configuration management. Configs are composed from:
- `experiments/configs/config.yaml` - Main config with defaults
- `experiments/configs/data/` - Data paths and split configs
- `experiments/configs/model/` - Model architectures (transcriptomics/, vision/)
- `experiments/configs/evaluation/` - Evaluation settings

Models and trainers are instantiated via `hydra.utils.instantiate()` using `_target_` fields in YAML configs.

### Core Components

**Models** (`src/ops_multi_modal/models/`):
- `BaseModel` - Abstract interface requiring `forward()`, `get_representation()`, `compute_loss()`
- `SCVIModel` - scVI wrapper for transcriptomics (handles its own data loading via AnnData)
- `PCAModel`, `LinearModel` - Simple baselines

**Training** (`src/ops_multi_modal/training/`):
- `BaseTrainer` - Generic PyTorch training loop
- `SCVITrainer` - Specialized trainer for scVI (delegates to scvi-tools internals)

**Evaluation** (`src/ops_multi_modal/evaluation/`):
- `Evaluator` - Logistic regression and k-NN evaluation on learned representations

**Data Flow**:
1. `train.py` instantiates model/trainer via Hydra
2. Trainer loads data, performs stratified splits, preprocesses
3. Model trains and extracts latent representations
4. Evaluator runs classification on representations

### scVI-Specific Notes
- scVI models use AnnData objects, not standard PyTorch DataLoaders
- Preprocessing includes HVG selection via scanpy
- `batch_key` config enables batch correction (set to column name in `adata.obs`)
- Training uses scvi-tools' internal PyTorch Lightning trainer

## Code Standards

- **Docstrings**: Numpy-style required for public functions/classes
- **Line length**: 88 characters
- **Type hints**: Required for all functions in `src/`
- **Linting**: ruff with pycodestyle, pyflakes, pydocstyle, isort, pyupgrade
- **Type checking**: mypy in strict mode

## Benchmark Design Principles

- Design evaluation splits that simulate realistic experimental scenarios (replicate-based, experiment-based)
- Test under conditions with laboratory variability
- Compare foundation models against classical fit-to-data baselines
- Enable evaluation of treatment identification and MoA discovery tasks
