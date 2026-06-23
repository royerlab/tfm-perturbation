# tfm-perturbation

Tabular foundation models (TabICL, TabPFN) for perturbation-response prediction.

`tfm-perturbation` is a benchmarking framework for predicting cellular responses
to perturbations across cell types. Its core pipeline matches cells between a
labelled *source* cell type and held-out *target* cell types — using either
nearest-neighbour (`nn`) or optimal-transport (`ot`) matching — and predicts the
target response with a tabular foundation model (TabICL / TabPFN) or a CatBoost
baseline. Everything is Hydra-configured for reproducibility.

## Installation

```bash
pip install -e ".[dev]"      # full stack
# or, with uv:
uv pip install -e ".[dev]"
```

## Quick start: the cell-match pipeline

The consolidated entrypoint `tfm-cellmatch` runs the TabICL/TabPFN + NN/OT
pipeline. It is a thin wrapper over the Hydra training script and is installed as
a console script:

```bash
tfm-cellmatch \
    --model tabicl \                 # tabicl | tabpfn | catboost
    --matching ot \                  # ot | nn
    --data data/donor_1_hvg2k.h5ad \
    --source-cell-type "T cells" \
    --target-cell-types "NK cells" "B cells" "Myeloid cells" \
    --n-pca 50 \
    --output-dir runs/tabicl_ot_donor1
```

Any extra arguments are forwarded verbatim as Hydra overrides, e.g.
`model.tabicl_regressor.n_estimators=16`. Run `tfm-cellmatch --help` for the full
argument list.

Under the hood this composes a Hydra config and invokes
`experiments/scripts/train.py`, so the equivalent low-level call is also
supported:

```bash
python experiments/scripts/train.py --config-name config \
    model=transcriptomics/tabicl_cellmatch_base \
    model.matching_method=ot model.n_pca=50 \
    'model.data_file_path=data/donor_1_hvg2k.h5ad' \
    'model.source_cell_type=T cells' \
    'model.target_cell_types=[NK cells,B cells,Myeloid cells]'
```

Batch SLURM wrappers for the OpenProblems HVG benchmark live in
`scripts/openproblems_hvg2k/` (`run_tabicl_{nn,ot}.sh`, `run_tabpfn_{nn,ot}.sh`,
`run_catboost_{nn,ot}.sh`).

## Reproducing the paper

The `paper/` directory is self-contained: every figure and table regenerates
from the checked-in raw CSVs in `paper/tables/raw/`. See `paper/README.md` for
details. A minimal plotting environment is available via the `paper` extra:

```bash
pip install -e ".[paper]"
```

## Precompute PRESAGE DEGs

Precompute perturb_multimodal pseudobulk PRESAGE DEGs:

```bash
python scripts/precompute_perturb_multimodal_presage_degs.py \
  --degs-dir /path/to/perturb_multimodal/processed/degs
```
