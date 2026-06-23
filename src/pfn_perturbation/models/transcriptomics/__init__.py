"""Transcriptomics models."""

import os

os.environ.setdefault("SCIPY_ARRAY_API", "1")

__all__ = []

# Import models if available
try:
    from pfn_perturbation.models.transcriptomics.pca import PCAModel  # noqa: F401

    __all__.append("PCAModel")
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.linear import LinearModel  # noqa: F401

    __all__.append("LinearModel")
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.presage import (
        PRESAGEModel,  # noqa: F401
    )

    __all__.append("PRESAGEModel")
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.tabicl_multiview import (  # noqa: F401
        TabICLMultiviewModel,
    )

    __all__.append("TabICLMultiviewModel")
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.tabpfn_multiview import (  # noqa: F401
        TabPFNMultiviewModel,
    )

    __all__.append("TabPFNMultiviewModel")
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.catboost_multiview import (  # noqa: F401
        CatBoostMultiviewModel,
    )

    __all__.append("CatBoostMultiviewModel")
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.nonparametric_baselines import (  # noqa: F401
        BootstrapErrorModel,
        MeanBaselineModel,
    )

    __all__.extend(["BootstrapErrorModel", "MeanBaselineModel"])
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.scgpt import ScGPTModel  # noqa: F401

    __all__.append("ScGPTModel")
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.sclambda import (
        ScLAMBDAModel,  # noqa: F401
    )

    __all__.append("ScLAMBDAModel")
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.tabicl_cellmatch import (  # noqa: F401
        TabICLCellMatchModel,
    )

    __all__.append("TabICLCellMatchModel")
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.catboost_cellmatch import (  # noqa: F401
        CatBoostCellMatchModel,
    )

    __all__.append("CatBoostCellMatchModel")
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.nb_cellmatch import (  # noqa: F401
        NBCellMatchModel,
    )

    __all__.append("NBCellMatchModel")
except ImportError:
    pass

try:
    from pfn_perturbation.models.transcriptomics.tabpfn_cellmatch import (  # noqa: F401
        TabPFNCellMatchModel,
    )

    __all__.append("TabPFNCellMatchModel")
except ImportError:
    pass
