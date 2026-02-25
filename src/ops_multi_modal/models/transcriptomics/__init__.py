"""Transcriptomics models."""

__all__ = []

# Import models if available
try:
    from ops_multi_modal.models.transcriptomics.pca import PCAModel  # noqa: F401

    __all__.append("PCAModel")
except ImportError:
    pass

try:
    from ops_multi_modal.models.transcriptomics.linear import LinearModel  # noqa: F401

    __all__.append("LinearModel")
except ImportError:
    pass

try:
    from ops_multi_modal.models.transcriptomics.scvi import SCVIModel  # noqa: F401

    __all__.append("SCVIModel")
except ImportError:
    pass

try:
    from ops_multi_modal.models.transcriptomics.scldm import SCLDMModel  # noqa: F401

    __all__.append("SCLDMModel")
except ImportError:
    pass

try:
    from ops_multi_modal.models.transcriptomics.presage import PRESAGEModel  # noqa: F401

    __all__.append("PRESAGEModel")
except ImportError:
    pass

try:
    from ops_multi_modal.models.transcriptomics.tabicl_multiview import (  # noqa: F401
        TabICLMultiviewModel,
    )

    __all__.append("TabICLMultiviewModel")
except ImportError:
    pass

try:
    from ops_multi_modal.models.transcriptomics.catboost_multiview import (  # noqa: F401
        CatBoostMultiviewModel,
    )

    __all__.append("CatBoostMultiviewModel")
except ImportError:
    pass
