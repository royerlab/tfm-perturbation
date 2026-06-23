"""pfn-perturbation.

Tabular foundation models (TabICL, TabPFN) for perturbation-response
prediction, with nearest-neighbour / optimal-transport cell matching.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pfn-perturbation")
except PackageNotFoundError:
    __version__ = "uninstalled"


__all__ = ["__version__"]
