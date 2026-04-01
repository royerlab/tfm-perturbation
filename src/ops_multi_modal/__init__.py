"""OPS Multi-Modal Benchmark.

A benchmarking framework for evaluating unimodal and multimodal representations
for perturbation prediction using OPS imaging and CROP-seq transcriptomics data.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ops_multi_modal")
except PackageNotFoundError:
    __version__ = "uninstalled"


__all__ = ["__version__"]
