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

### PRESAGE paper datasets

```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_replogle_k562_essential model.max_epochs=1
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_replogle_k562_essential_unfiltered model.max_epochs=1
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_replogle_rpe1_essential model.max_epochs=1
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_replogle_rpe1_essential_unfiltered model.max_epochs=1
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_nadig_jurkat model.max_epochs=1
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py --config-name presage_nadig_hepg2 model.max_epochs=1
```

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

## Notes

- `eval_only` classifier evaluation expects precomputed representations at:
  `data.output_dir/representations/latent_representations.h5ad`
- Vision model configs under `experiments/configs/model/vision/` are placeholders and
  currently reference unimplemented classes.
