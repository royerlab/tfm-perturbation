# ops_multi_modal
Benchmarking framework for unimodal and multimodal representations in perturbation
prediction using OPS imaging and CROP-seq transcriptomics data. Provides
Hydra-configured training and evaluation for transcriptomics and vision models,
enabling treatment-matched benchmarks inspired by scGeneScope.

## Quick start
```bash
pip install -e ".[dev]"
python experiments/scripts/train.py --config-name presage
```

## Precompute PRESAGE DEGs

Precompute perturb_multimodal pseudobulk PRESAGE DEGs:
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python scripts/precompute_perturb_multimodal_presage_degs.py \
  --degs-dir /hpc/projects/icd.fast.ops/multpert/perturb_multimodal/processed/degs
```
