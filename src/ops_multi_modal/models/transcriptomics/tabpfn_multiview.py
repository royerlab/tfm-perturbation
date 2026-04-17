"""Multiview TabPFN model — swaps TabICLRegressor for TabPFNRegressor."""

from __future__ import annotations

import logging
from typing import Any, Mapping

import numpy as np
from omegaconf import DictConfig, OmegaConf
from tabpfn import TabPFNRegressor  # type: ignore[import-untyped]

from ops_multi_modal.models.transcriptomics.tabicl_multiview import (
    TabICLMultiviewModel,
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
    "n_jobs": None,
    "inference_config": None,
}


class TabPFNMultiviewModel(TabICLMultiviewModel):
    """Multiview model using TabPFN as the tabular foundation model backend."""

    def __init__(
        self,
        tabpfn_regressor: Mapping[str, Any] | DictConfig | None = None,
        **kwargs: Any,
    ) -> None:
        # Pop tabicl_regressor from kwargs if present (from base config inheritance)
        # to avoid passing it to the parent, then inject a dummy so the parent
        # constructor doesn't fail on validation.
        kwargs.pop("tabicl_regressor", None)
        # Pass a minimal valid tabicl_regressor to satisfy parent __init__
        super().__init__(tabicl_regressor={}, **kwargs)
        # Now store our own config
        self._tabpfn_regressor_config = self._coerce_tabpfn_regressor_config(
            tabpfn_regressor
        )

    @classmethod
    def _coerce_tabpfn_regressor_config(
        cls,
        config: Mapping[str, Any] | DictConfig | None,
    ) -> dict[str, Any]:
        """Validate and merge user config with TabPFN defaults."""
        if config is None:
            resolved: dict[str, Any] = {}
        elif isinstance(config, DictConfig):
            container = OmegaConf.to_container(config, resolve=True)
            if not isinstance(container, dict):
                raise TypeError("tabpfn_regressor must resolve to a mapping.")
            resolved = dict(container)
        else:
            resolved = dict(config)

        unknown = sorted(set(resolved) - set(TABPFN_REGRESSOR_DEFAULTS))
        if unknown:
            raise ValueError(f"Unknown tabpfn_regressor keys: {unknown}")

        merged = {**TABPFN_REGRESSOR_DEFAULTS, **resolved}
        merged["n_estimators"] = int(merged["n_estimators"])
        merged["softmax_temperature"] = float(merged["softmax_temperature"])
        merged["average_before_softmax"] = bool(merged["average_before_softmax"])
        merged["model_path"] = str(merged["model_path"])
        merged["device"] = str(merged["device"])
        merged["ignore_pretraining_limits"] = bool(merged["ignore_pretraining_limits"])
        merged["inference_precision"] = str(merged["inference_precision"])
        merged["fit_mode"] = str(merged["fit_mode"])
        merged["memory_saving_mode"] = str(merged["memory_saving_mode"])
        merged["random_state"] = (
            None if merged["random_state"] is None else int(merged["random_state"])
        )
        merged["n_preprocessing_jobs"] = int(merged["n_preprocessing_jobs"])
        merged["n_jobs"] = (
            None if merged["n_jobs"] is None else int(merged["n_jobs"])
        )
        merged["inference_config"] = cls._coerce_inference_config(
            merged["inference_config"]
        )
        return merged

    def _tabpfn_regressor_kwargs(self) -> dict[str, Any]:
        """Return kwargs for TabPFNRegressor constructor."""
        return dict(self._tabpfn_regressor_config)

    # -- Hook overrides --------------------------------------------------

    def _make_regressor(self) -> Any:
        """Create a TabPFNRegressor instance."""
        return TabPFNRegressor(**self._tabpfn_regressor_kwargs())

    def _fit_regressor(self, reg: Any, X: np.ndarray, y: np.ndarray) -> None:
        """Fit TabPFNRegressor (caching handled by fit_mode in constructor)."""
        reg.fit(X, y)

    def _predict_regressor(
        self, reg: Any, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict mean using TabPFN; variance returned as zeros.

        Quantile-based variance estimation is skipped for performance
        (~3x speedup). Variance is only used when
        ``fusion_weighting_mode="variance_modulated"``, which is not the
        default.
        """
        mean = np.asarray(
            reg.predict(X, output_type="mean"), dtype=np.float32
        ).reshape(-1)
        return mean, np.zeros_like(mean)
