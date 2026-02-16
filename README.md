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
