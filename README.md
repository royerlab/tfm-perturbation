# ops_multi_modal
Benchmarking framework for unimodal and multimodal representations in perturbation
prediction using OPS imaging and CROP-seq transcriptomics data. Provides
Hydra-configured training and evaluation for transcriptomics and vision models,
enabling treatment-matched benchmarks inspired by scGeneScope.

## Quick start
```bash
pip install -e ".[dev]"
python experiments/scripts/train.py model=transcriptomics/scvi
```

## Build CellxState PRESAGE embedding
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python scripts/generate_cellxstate_presage_embedding.py
```

This creates a PRESAGE-compatible `.pkl` at:
`/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/cellxstate_ops_cellprofiler_pseudoguide_mean.pkl`

Batch-matched control subtraction variant:
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python scripts/generate_cellxstate_presage_embedding.py \
  --batch-col <batch_column_in_adata_obs> \
  --output-pkl /hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/cellxstate_ops_cellprofiler_pseudoguide_batchmatched_mean.pkl
```

Note: the current imaging zarr has `sgRNA`, `n_cells`, and `perturbation` columns only, so batch-matched mode requires an input AnnData that includes an explicit batch column.

Precompute persistent CellxState PRESAGE DEGs:
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python scripts/precompute_cellxstate_presage_degs.py \
  --degs-dir /hpc/projects/icd.fast.ops/multpert/cellxstate/degs
```

Precompute perturb_multimodal pseudobulk PRESAGE DEGs:
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python scripts/precompute_perturb_multimodal_presage_degs.py \
  --degs-dir /hpc/projects/icd.fast.ops/multpert/perturb_multimodal/processed/degs
```
