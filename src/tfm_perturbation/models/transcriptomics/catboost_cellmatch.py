"""CatBoost variant of the cell-match cross-cell-type prediction pipeline.

Identical to :class:`TabICLCellMatchModel` except prediction uses a single
CatBoostRegressor(MultiRMSE) that predicts all PCA components at once.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
from catboost import CatBoostRegressor  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler

from tfm_perturbation.models.transcriptomics.catboost_multiview import (
    CATBOOST_DEFAULTS,
)
from tfm_perturbation.models.transcriptomics.tabicl_cellmatch import (
    TabICLCellMatchModel,
)

log = logging.getLogger(__name__)


class CatBoostCellMatchModel(TabICLCellMatchModel):
    """Cell-match prediction using CatBoost(MultiRMSE) instead of TabICL.

    Inherits the full ``fit()`` pipeline (data loading, PCA, matching,
    inverse-PCA, evaluation, saving) from :class:`TabICLCellMatchModel`.
    Only the per-component prediction step is replaced.

    Parameters
    ----------
    catboost_params : Mapping or None
        Overrides for :class:`CatBoostRegressor` constructor.
        Merged with ``CATBOOST_DEFAULTS``.
    **kwargs
        Forwarded to :class:`TabICLCellMatchModel.__init__`.
    """

    def __init__(
        self,
        catboost_params: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        # Remove TabICL-specific args that don't apply
        kwargs.pop("tabicl_regressor", None)
        kwargs.pop("log_progress_every_components", None)
        super().__init__(**kwargs)
        self._catboost_config = self._coerce_catboost_config(catboost_params)

    # ------------------------------------------------------------------
    # Config coercion
    # ------------------------------------------------------------------
    @staticmethod
    def _coerce_catboost_config(
        config: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Merge user overrides with defaults, coerce OmegaConf."""
        if config is None:
            resolved: dict[str, Any] = {}
        else:
            try:
                from omegaconf import DictConfig, OmegaConf

                if isinstance(config, DictConfig):
                    container = OmegaConf.to_container(config, resolve=True)
                    if not isinstance(container, dict):
                        raise TypeError("catboost_params must resolve to a mapping.")
                    resolved = dict(container)
                else:
                    resolved = dict(config)
            except ImportError:
                resolved = dict(config)
        return {**CATBOOST_DEFAULTS, **resolved}

    def _catboost_kwargs(self) -> dict[str, Any]:
        """Build kwargs dict for CatBoostRegressor constructor."""
        kw = dict(self._catboost_config)
        kw["loss_function"] = "MultiRMSE"
        return {k: v for k, v in kw.items() if v is not None}

    # ------------------------------------------------------------------
    # Override: predict all PCA components at once with CatBoost
    # ------------------------------------------------------------------
    def _predict_per_component(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_test_dict: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Train CatBoost(MultiRMSE) on all PCA components and predict.

        Parameters
        ----------
        X_train : np.ndarray
            (n_matched, k) source ctrl PCA scores.
        Y_train : np.ndarray
            (n_matched, k) target ctrl PCA scores.
        X_test_dict : dict[str, np.ndarray]
            ``{key: (n_cells, k)}`` PCA scores to predict for.

        Returns
        -------
        ``{key: (n_cells, k)}`` predicted target PCA scores.
        """
        x_scaler = StandardScaler()
        X_train_s = x_scaler.fit_transform(X_train).astype(np.float32)

        cb = CatBoostRegressor(**self._catboost_kwargs())
        cb.fit(X_train_s, Y_train)
        log.info("  [CatBoost] fitted MultiRMSE on %d components", Y_train.shape[1])

        predictions: dict[str, np.ndarray] = {}
        for key, Xt in X_test_dict.items():
            Xt_s = x_scaler.transform(Xt).astype(np.float32)
            pred = cb.predict(Xt_s)
            predictions[key] = np.asarray(pred, dtype=np.float32)

        return predictions
