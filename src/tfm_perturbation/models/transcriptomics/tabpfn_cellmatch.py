"""TabPFN variant of the cell-match cross-cell-type prediction pipeline.

Identical to :class:`TabICLCellMatchModel` except prediction uses
:class:`TabPFNRegressor` instead of :class:`TabICLRegressor`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor  # type: ignore[import-untyped]

from tfm_perturbation.models.transcriptomics.tabicl_cellmatch import (
    TabICLCellMatchModel,
)

log = logging.getLogger(__name__)

TABPFN_REGRESSOR_DEFAULTS: dict[str, Any] = {
    "n_estimators": 8,
    "softmax_temperature": 0.9,
    "average_before_softmax": False,
    "model_path": "auto",
    "device": "auto",
    "ignore_pretraining_limits": False,
    "inference_precision": "auto",
    "fit_mode": "fit_preprocessors",
    "memory_saving_mode": "auto",
    "random_state": 0,
    "n_preprocessing_jobs": 1,
    "inference_config": None,
}


class TabPFNCellMatchModel(TabICLCellMatchModel):
    """Cell-match prediction using TabPFNRegressor instead of TabICL.

    Inherits the full ``fit()`` pipeline (data loading, PCA, matching,
    inverse-PCA, evaluation, saving) from :class:`TabICLCellMatchModel`.
    Only the per-component prediction step is replaced.

    Parameters
    ----------
    tabpfn_regressor : Mapping or None
        Overrides for :class:`TabPFNRegressor` constructor.
        Merged with ``TABPFN_REGRESSOR_DEFAULTS``.
    **kwargs
        Forwarded to :class:`TabICLCellMatchModel.__init__`.
    """

    def __init__(
        self,
        tabpfn_regressor: Mapping[str, Any] | DictConfig | None = None,
        **kwargs: Any,
    ) -> None:
        # Remove TabICL-specific args that don't apply
        kwargs.pop("tabicl_regressor", None)
        super().__init__(**kwargs)
        self._tabpfn_config = self._coerce_tabpfn_config(tabpfn_regressor)

    # ------------------------------------------------------------------
    # Config coercion
    # ------------------------------------------------------------------
    @staticmethod
    def _coerce_tabpfn_config(
        config: Mapping[str, Any] | DictConfig | None,
    ) -> dict[str, Any]:
        """Merge user overrides with defaults, coerce OmegaConf."""
        if config is None:
            resolved: dict[str, Any] = {}
        elif isinstance(config, DictConfig):
            container = OmegaConf.to_container(config, resolve=True)
            if not isinstance(container, dict):
                raise TypeError("tabpfn_regressor must resolve to a mapping.")
            resolved = dict(container)
        else:
            resolved = dict(config)
        return {**TABPFN_REGRESSOR_DEFAULTS, **resolved}

    # ------------------------------------------------------------------
    # Override: predict per PCA component with TabPFN
    # ------------------------------------------------------------------
    def _predict_per_component(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_test_dict: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Train TabPFN per PCA component and predict for each test set.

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
        n_outputs = Y_train.shape[1]
        x_scaler = StandardScaler()
        X_train_s = x_scaler.fit_transform(X_train).astype(np.float32)

        predictions: dict[str, np.ndarray] = {
            key: np.zeros((Xt.shape[0], n_outputs), dtype=np.float32)
            for key, Xt in X_test_dict.items()
        }

        kw = {k: v for k, v in self._tabpfn_config.items() if v is not None}
        reg = TabPFNRegressor(**kw)

        for j in range(n_outputs):
            y_j = Y_train[:, j].astype(np.float32).ravel()
            reg.fit(X_train_s, y_j)

            for key, Xt in X_test_dict.items():
                Xt_s = x_scaler.transform(Xt).astype(np.float32)
                pred = reg.predict(Xt_s)
                predictions[key][:, j] = np.asarray(pred, dtype=np.float32).ravel()

            if (j + 1) % self.log_progress_every_components == 0 or j == n_outputs - 1:
                log.info("  [TabPFN] fitted component %d/%d", j + 1, n_outputs)

        return predictions
