"""Multiview TabICL model integrated with the train.py entrypoint."""

from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any, Mapping

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import scanpy as sc  # type: ignore[import-untyped]
import torch
from omegaconf import DictConfig, OmegaConf
from scipy.stats import kurtosis, ortho_group
from sklearn.cross_decomposition import CCA, PLSRegression  # type: ignore[import-untyped]
from sklearn.decomposition import NMF, PCA, FastICA  # type: ignore[import-untyped]
from sklearn.linear_model import Lasso, Ridge  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
from sklearn.random_projection import GaussianRandomProjection  # type: ignore[import-untyped]
from tabicl import TabICLRegressor  # type: ignore[import-untyped]

from ops_multi_modal.evaluation import (
    PresageEvaluatorWrapper,
    compute_or_load_presage_degs,
)
from ops_multi_modal.models.base import BaseModel
from ops_multi_modal.utils import (
    load_split_json,
    normalize_perturbation_label,
    to_dense_float32,
)

log = logging.getLogger(__name__)

TABICL_REGRESSOR_DEFAULTS: dict[str, Any] = {
    "n_estimators": 8,
    "norm_methods": None,
    "feat_shuffle_method": "latin",
    "outlier_threshold": 4.0,
    "batch_size": 8,
    "model_path": None,
    "allow_auto_download": True,
    "checkpoint_version": "tabicl-regressor-v2-20260212.ckpt",
    "device": None,
    "use_amp": "auto",
    "use_fa3": "auto",
    "offload_mode": "auto",
    "disk_offload_dir": None,
    "random_state": 42,
    "n_jobs": None,
    "verbose": False,
    "inference_config": None,
}


_VALID_DECOMPOSITIONS = {
    "pca",
    "ica",
    "ica_fullrank",
    "nmf",
    "none",
    "pca_tail",
    "pca_random_rot",
    "gaussian_projection",
}
_VALID_CROSS_DECOMPOSITIONS = {"none", "pls", "cca"}
_VALID_ICA_ALGORITHMS = {"parallel", "deflation"}
_VALID_TRAIN_SELECTIONS = {"random", "fps_effect"}
_VALID_ICA_FUNS = {"logcosh", "exp", "cube"}


class _IdentityDecomposition:
    """No-op decomposition for predicting raw targets without dimensionality reduction."""

    _n_features: int = 0

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self._n_features = X.shape[1]
        return X.astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X.astype(np.float32)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return X.astype(np.float32)


class _PCATail:
    """PCA keeping the bottom `n_components` (lowest-variance) components.

    Fits PCA at the full available rank, then slices to the tail. Matches the
    sklearn PCA contract (components_, mean_, fit_transform / transform /
    inverse_transform) so downstream code in this module treats it as PCA.
    """

    def __init__(self, n_components: int) -> None:
        self.n_components = int(n_components)
        self._pca: PCA | None = None
        self.components_: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.mean_: np.ndarray = np.zeros(0, dtype=np.float32)
        self._start: int = 0

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        max_rank = int(min(X.shape[0], X.shape[1]))
        if self.n_components > max_rank:
            raise ValueError(
                f"pca_tail: n_components={self.n_components} exceeds max rank {max_rank}."
            )
        self._pca = PCA(n_components=max_rank)
        Z = self._pca.fit_transform(X)
        self._start = max_rank - self.n_components
        self.components_ = np.asarray(
            self._pca.components_[self._start :], dtype=np.float32
        )
        self.mean_ = np.asarray(self._pca.mean_, dtype=np.float32)
        return Z[:, self._start :].astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self._pca is not None, "pca_tail: call fit_transform first."
        return self._pca.transform(X)[:, self._start :].astype(np.float32)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return (np.asarray(Z) @ self.components_ + self.mean_).astype(np.float32)


class _PCARandomRot:
    """PCA followed by a fixed random orthogonal rotation of the basis.

    Same subspace as PCA (span of top-`n_components`) and same Parseval
    identity (rows of `components_` remain orthonormal), but the axes are
    scrambled, destroying variance ordering.
    """

    def __init__(self, n_components: int, random_state: int = 42) -> None:
        self.n_components = int(n_components)
        self.random_state = int(random_state)
        self._pca: PCA | None = None
        self._R: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.components_: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.mean_: np.ndarray = np.zeros(0, dtype=np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self._pca = PCA(n_components=self.n_components)
        Z = self._pca.fit_transform(X)
        R = ortho_group.rvs(self.n_components, random_state=self.random_state)
        self._R = np.asarray(R, dtype=np.float32)
        self.components_ = (self._R.T @ self._pca.components_).astype(np.float32)
        self.mean_ = np.asarray(self._pca.mean_, dtype=np.float32)
        return (Z @ self._R).astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self._pca is not None, "pca_random_rot: call fit_transform first."
        return (self._pca.transform(X) @ self._R).astype(np.float32)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return (np.asarray(Z) @ self.components_ + self.mean_).astype(np.float32)


class _GaussianProjection:
    """Random Gaussian projection with QR-orthonormalized rows (Parseval).

    The raw `GaussianRandomProjection` rows are only asymptotically
    orthonormal; we re-orthonormalize so that inverse_transform = Z @ components_
    is exact on the projected subspace (matches PCA / PCA-rotation behavior).
    """

    def __init__(self, n_components: int, random_state: int = 42) -> None:
        self.n_components = int(n_components)
        self.random_state = int(random_state)
        self.components_: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.mean_: np.ndarray = np.zeros(0, dtype=np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        proj = GaussianRandomProjection(
            n_components=self.n_components, random_state=self.random_state
        )
        proj.fit(X)
        Q, _ = np.linalg.qr(np.asarray(proj.components_, dtype=np.float64).T)
        self.components_ = Q.T.astype(np.float32)
        self.mean_ = X.mean(axis=0).astype(np.float32)
        return ((X - self.mean_) @ self.components_.T).astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) @ self.components_.T).astype(np.float32)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return (np.asarray(Z) @ self.components_ + self.mean_).astype(np.float32)


class _ICAFullRank:
    """Full-rank FastICA; keeps n_components sources ordered by |excess kurtosis|.

    sklearn's ``FastICA(n_components=k)`` with unit-variance whitening PCA-reduces
    to the top-k variance subspace before rotating. This wrapper instead fits
    FastICA at the maximum feasible rank (``min(n_samples, n_features)``) and
    selects the ``n_components`` most non-Gaussian sources by absolute excess
    kurtosis, so the resulting basis is not confined to the top-k PCA subspace.
    """

    def __init__(
        self,
        n_components: int,
        random_state: int = 42,
        algorithm: str = "parallel",
        fun: str = "logcosh",
    ) -> None:
        self.n_components = int(n_components)
        self.random_state = int(random_state)
        self.algorithm = str(algorithm)
        self.fun = str(fun)
        self._ica: FastICA | None = None
        self._idx: np.ndarray = np.zeros(0, dtype=np.int64)
        self.components_: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.mixing_: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.mean_: np.ndarray = np.zeros(0, dtype=np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        # Centering costs one dof, so effective rank is min(n-1, p).
        full_rank = int(min(X.shape[0] - 1, X.shape[1]))
        if self.n_components > full_rank:
            raise ValueError(
                f"ica_fullrank: n_components={self.n_components} exceeds "
                f"max rank {full_rank}."
            )
        self._ica = FastICA(
            n_components=full_rank,
            whiten="unit-variance",
            algorithm=self.algorithm,
            fun=self.fun,
            random_state=self.random_state,
            max_iter=1000,
        )
        S = self._ica.fit_transform(X)
        kurt = kurtosis(S, axis=0, bias=False)
        order = np.argsort(-np.abs(kurt))[: self.n_components]
        self._idx = np.sort(order.astype(np.int64))
        self.components_ = np.asarray(
            self._ica.components_[self._idx], dtype=np.float32
        )
        self.mixing_ = np.asarray(
            self._ica.mixing_[:, self._idx], dtype=np.float32
        )
        self.mean_ = np.asarray(self._ica.mean_, dtype=np.float32)
        return S[:, self._idx].astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self._ica is not None, "ica_fullrank: call fit_transform first."
        return self._ica.transform(X)[:, self._idx].astype(np.float32)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return (np.asarray(Z) @ self.mixing_.T + self.mean_).astype(np.float32)


def _make_decomposition(
    method: str,
    n_components: int,
    random_state: int = 42,
    ica_algorithm: str = "parallel",
    ica_fun: str = "logcosh",
    geometry_seed: int = 42,
) -> Any:
    """Factory for decomposition objects (returns raw sklearn estimators)."""
    method = method.lower()
    if method == "none":
        return _IdentityDecomposition()
    if method == "pca":
        return PCA(n_components=n_components)
    if method == "ica":
        return FastICA(
            n_components=n_components,
            algorithm=ica_algorithm,
            fun=ica_fun,
            random_state=random_state,
            max_iter=1000,
        )
    if method == "ica_fullrank":
        return _ICAFullRank(
            n_components,
            random_state=random_state,
            algorithm=ica_algorithm,
            fun=ica_fun,
        )
    if method == "nmf":
        return NMF(
            n_components=n_components,
            random_state=random_state,
            max_iter=500,
            init="nndsvda",
        )
    if method == "pca_tail":
        return _PCATail(n_components)
    if method == "pca_random_rot":
        return _PCARandomRot(n_components, random_state=geometry_seed)
    if method == "gaussian_projection":
        return _GaussianProjection(n_components, random_state=geometry_seed)
    raise ValueError(f"Unknown decomposition method '{method}'. Use: {_VALID_DECOMPOSITIONS}")


def _shift_nonneg(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shift data to non-negative per feature for NMF. Returns (X_shifted, shift)."""
    shift = np.maximum(0.0, -X.min(axis=0) + 1e-8).astype(np.float32)
    return (X + shift[None, :]).astype(np.float32), shift


def _reconstruction_components(decomp: Any) -> np.ndarray:
    """Get matrix M (n_components, n_features) for variance propagation.

    inverse_transform(W) ≈ W @ M (ignoring mean/shift).
    """
    if isinstance(decomp, (PLSRegression, CCA)):
        return np.asarray(decomp.y_loadings_.T, dtype=np.float32)
    if isinstance(decomp, (FastICA, _ICAFullRank)) and hasattr(decomp, "mixing_"):
        return np.asarray(decomp.mixing_.T, dtype=np.float32)
    return np.asarray(decomp.components_, dtype=np.float32)


def _cross_decomp_y_inverse_transform(model: Any, Y_scores: np.ndarray) -> np.ndarray:
    """Reconstruct Y from cross-decomposition score space.

    Works with both PLSRegression and CCA — both store y_loadings_ and _y_mean.
    """
    return (Y_scores @ model.y_loadings_.T + model._y_mean).astype(np.float32)


def _to_json_safe(value: Any) -> Any:
    """Recursively convert numpy values to JSON-serializable Python types."""
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _normalize_labels(labels: list[str], control_label: str) -> list[str]:
    """Normalize perturbation labels with PRESAGE-compatible mapping."""
    return [normalize_perturbation_label(x, control_label) for x in labels]


def _split_labels_for_modality(
    split_labels: Mapping[str, list[str]],
    available_labels: set[str],
    control_label: str,
) -> dict[str, list[str]]:
    """Filter split labels to perturbations available for one modality."""
    out: dict[str, list[str]] = {}
    for split_name in ("train", "val", "test"):
        normalized = _normalize_labels(list(split_labels[split_name]), control_label)
        out[split_name] = sorted([x for x in normalized if x in available_labels])
    return out


def _learn_modality_uncertainty_calibration(
    per_modality: Mapping[str, dict[str, Any]],
    prediction_key: str,
    epsilon: float,
) -> dict[str, dict[str, float]]:
    """Fit modality-wise uncertainty calibration on validation split."""
    fitted: dict[str, dict[str, float]] = {}
    raw_rank_weights: dict[str, float] = {}
    for modality_name, modality_result in per_modality.items():
        val_table = modality_result["val"]
        preds = np.asarray(val_table[prediction_key], dtype=np.float32)
        tgts = np.asarray(val_table["true_values"], dtype=np.float32)
        variances = np.asarray(val_table["variance_predictions"], dtype=np.float32)
        if preds.size == 0 or tgts.size == 0 or variances.size == 0:
            continue
        if preds.shape != tgts.shape or preds.shape != variances.shape:
            raise ValueError(
                f"Unexpected shape mismatch for modality '{modality_name}' "
                f"({prediction_key}={preds.shape}, true_values={tgts.shape}, "
                f"variance_predictions={variances.shape})"
            )
        sample_error = np.mean(np.square(preds - tgts), axis=1).astype(np.float32)
        sample_uncertainty = np.mean(
            np.clip(variances, a_min=0.0, a_max=None), axis=1
        ).astype(np.float32)
        calibration = float(
            np.mean(sample_error / (sample_uncertainty + float(epsilon)))
        )
        avg_uncertainty = float(np.mean(sample_uncertainty))
        avg_error = float(np.mean(sample_error))
        rank_weight_raw = float(1.0 / (calibration * avg_uncertainty + float(epsilon)))
        fitted[modality_name] = {
            "calibration": calibration,
            "avg_uncertainty": avg_uncertainty,
            "avg_error": avg_error,
            "rank_weight_raw": rank_weight_raw,
        }
        raw_rank_weights[modality_name] = rank_weight_raw

    if not raw_rank_weights:
        return fitted
    norm = float(sum(raw_rank_weights.values()))
    if norm <= 0:
        uniform = 1.0 / float(len(raw_rank_weights))
        for modality_name in raw_rank_weights:
            fitted[modality_name]["rank_weight"] = uniform
        return fitted
    for modality_name, raw_w in raw_rank_weights.items():
        fitted[modality_name]["rank_weight"] = float(raw_w / norm)
    return fitted


def _fuse_uncertainty_weighted_split(
    per_modality: Mapping[str, dict[str, Any]],
    split_name: str,
    gene_index: Mapping[str, int],
    gene_matrix: np.ndarray,
    prediction_key: str,
    calibration: Mapping[str, Mapping[str, float]],
    epsilon: float,
    weighting_mode: str,
) -> dict[str, Any]:
    """Fuse per-modality predictions with uncertainty-aware weights."""
    split_union = sorted(
        {
            pert
            for modality_result in per_modality.values()
            for pert in modality_result[split_name]["perturbations"]
        }
    )
    if not split_union:
        return {
            "perturbations": [],
            "predictions": np.zeros((0, gene_matrix.shape[1]), dtype=np.float32),
            "variance_predictions": np.zeros(
                (0, gene_matrix.shape[1]), dtype=np.float32
            ),
            "true_values": np.zeros((0, gene_matrix.shape[1]), dtype=np.float32),
            "coverage": {},
            "n_modalities_used": np.zeros((0,), dtype=np.int64),
        }

    first_modality = next(iter(per_modality.values()))
    n_genes = np.asarray(first_modality[split_name][prediction_key]).shape[1]

    predictions = np.zeros((len(split_union), n_genes), dtype=np.float32)
    variances = np.zeros((len(split_union), n_genes), dtype=np.float32)
    true_values = np.zeros((len(split_union), n_genes), dtype=np.float32)
    n_modalities_used = np.zeros((len(split_union),), dtype=np.int64)
    coverage: dict[str, dict[str, Any]] = {}

    per_modality_index: dict[str, dict[str, int]] = {}
    for modality_name, modality_result in per_modality.items():
        perts = modality_result[split_name]["perturbations"]
        per_modality_index[modality_name] = {p: i for i, p in enumerate(perts)}

    for row_idx, pert in enumerate(split_union):
        available: list[str] = []
        pred_stack: list[np.ndarray] = []
        var_stack: list[np.ndarray] = []
        sample_weights: list[float] = []
        for modality_name, modality_result in per_modality.items():
            idx = per_modality_index[modality_name].get(pert)
            if idx is None:
                continue
            pred = np.asarray(
                modality_result[split_name][prediction_key], dtype=np.float32
            )[idx]
            var = np.asarray(
                modality_result[split_name]["variance_predictions"], dtype=np.float32
            )[idx]
            pred_stack.append(pred)
            var_stack.append(var)
            available.append(modality_name)
            rank_weight = float(
                calibration.get(modality_name, {}).get("rank_weight", 1.0)
            )
            if weighting_mode == "global":
                sample_weight = rank_weight
            elif weighting_mode == "variance_modulated":
                cal = float(calibration.get(modality_name, {}).get("calibration", 1.0))
                scalar_uncertainty = float(np.mean(np.clip(var, a_min=0.0, a_max=None)))
                sample_weight = rank_weight * (
                    1.0 / (cal * scalar_uncertainty + float(epsilon))
                )
            else:
                raise ValueError(
                    "weighting_mode must be one of {'global', 'variance_modulated'}."
                )
            sample_weights.append(sample_weight)

        if not pred_stack:
            continue
        weight_vec = np.asarray(sample_weights, dtype=np.float32)
        if float(np.sum(weight_vec)) <= 0:
            weight_vec = np.ones_like(weight_vec)
        weight_vec = weight_vec / np.sum(weight_vec)
        pred_arr = np.stack(pred_stack, axis=0).astype(np.float32)
        var_arr = np.stack(var_stack, axis=0).astype(np.float32)
        predictions[row_idx] = np.sum(
            pred_arr * weight_vec[:, None],
            axis=0,
            dtype=np.float32,
        ).astype(np.float32)
        variances[row_idx] = np.sum(
            var_arr * weight_vec[:, None],
            axis=0,
            dtype=np.float32,
        ).astype(np.float32)
        n_modalities_used[row_idx] = len(available)
        true_values[row_idx] = gene_matrix[gene_index[pert]].astype(np.float32)
        coverage[pert] = {
            "available_modalities": available,
            "n_available": len(available),
            "weights": {
                modality: float(weight_vec[i]) for i, modality in enumerate(available)
            },
        }

    valid = n_modalities_used > 0
    return {
        "perturbations": [split_union[i] for i in np.flatnonzero(valid)],
        "predictions": predictions[valid].astype(np.float32),
        "variance_predictions": variances[valid].astype(np.float32),
        "true_values": true_values[valid].astype(np.float32),
        "coverage": {k: coverage[k] for k in split_union if k in coverage},
        "n_modalities_used": n_modalities_used[valid].astype(np.int64),
    }


def _fuse_equal_weight_split(
    per_modality: Mapping[str, dict[str, Any]],
    split_name: str,
    gene_index: Mapping[str, int],
    gene_matrix: np.ndarray,
    prediction_key: str,
) -> dict[str, Any]:
    """Fuse per-modality predictions with equal weights per available modality."""
    split_union = sorted(
        {
            pert
            for modality_result in per_modality.values()
            for pert in modality_result[split_name]["perturbations"]
        }
    )
    if not split_union:
        return {
            "perturbations": [],
            "predictions": np.zeros((0, gene_matrix.shape[1]), dtype=np.float32),
            "variance_predictions": np.zeros(
                (0, gene_matrix.shape[1]), dtype=np.float32
            ),
            "true_values": np.zeros((0, gene_matrix.shape[1]), dtype=np.float32),
            "coverage": {},
            "n_modalities_used": np.zeros((0,), dtype=np.int64),
        }

    first_modality = next(iter(per_modality.values()))
    n_genes = np.asarray(first_modality[split_name][prediction_key]).shape[1]

    predictions = np.zeros((len(split_union), n_genes), dtype=np.float32)
    variances = np.zeros((len(split_union), n_genes), dtype=np.float32)
    true_values = np.zeros((len(split_union), n_genes), dtype=np.float32)
    n_modalities_used = np.zeros((len(split_union),), dtype=np.int64)
    coverage: dict[str, dict[str, Any]] = {}

    per_modality_index: dict[str, dict[str, int]] = {}
    for modality_name, modality_result in per_modality.items():
        perts = modality_result[split_name]["perturbations"]
        per_modality_index[modality_name] = {p: i for i, p in enumerate(perts)}

    for row_idx, pert in enumerate(split_union):
        available: list[str] = []
        pred_stack: list[np.ndarray] = []
        var_stack: list[np.ndarray] = []
        for modality_name, modality_result in per_modality.items():
            idx = per_modality_index[modality_name].get(pert)
            if idx is None:
                continue
            pred = np.asarray(
                modality_result[split_name][prediction_key], dtype=np.float32
            )[idx]
            var = np.asarray(
                modality_result[split_name]["variance_predictions"], dtype=np.float32
            )[idx]
            pred_stack.append(pred)
            var_stack.append(var)
            available.append(modality_name)

        if not pred_stack:
            continue

        pred_arr = np.stack(pred_stack, axis=0).astype(np.float32)
        var_arr = np.stack(var_stack, axis=0).astype(np.float32)
        predictions[row_idx] = np.mean(pred_arr, axis=0, dtype=np.float32).astype(
            np.float32
        )
        variances[row_idx] = np.mean(var_arr, axis=0, dtype=np.float32).astype(
            np.float32
        )
        n_modalities_used[row_idx] = len(available)
        true_values[row_idx] = gene_matrix[gene_index[pert]].astype(np.float32)
        uniform_weight = float(1.0 / len(available))
        coverage[pert] = {
            "available_modalities": available,
            "n_available": len(available),
            "weights": dict.fromkeys(available, uniform_weight),
        }

    valid = n_modalities_used > 0
    return {
        "perturbations": [split_union[i] for i in np.flatnonzero(valid)],
        "predictions": predictions[valid].astype(np.float32),
        "variance_predictions": variances[valid].astype(np.float32),
        "true_values": true_values[valid].astype(np.float32),
        "coverage": {k: coverage[k] for k in split_union if k in coverage},
        "n_modalities_used": n_modalities_used[valid].astype(np.int64),
    }


def _learn_stacking_weights(
    per_modality: Mapping[str, dict[str, Any]],
    split_name: str,
    alpha: float,
    method: str,
) -> tuple[np.ndarray, list[str]]:
    """Fit Ridge or Lasso stacking weights on validation gene-space predictions.

    Parameters
    ----------
    per_modality
        Per-modality results with gene-space predictions.
    split_name
        Split to fit on (typically "val").
    alpha
        Regularization strength.
    method
        "ridge" or "lasso".

    Returns
    -------
    weights
        Array of shape (n_modalities,) with learned stacking weights.
    modality_order
        List of modality names in the order corresponding to weights.
    """
    modality_names = sorted(per_modality.keys())
    if not modality_names:
        return np.array([], dtype=np.float32), []

    # Find common perturbations across all modalities
    pert_sets = [
        set(per_modality[m][split_name]["perturbations"])
        for m in modality_names
    ]
    common_perts = (
        sorted(set.intersection(*pert_sets)) if pert_sets else []
    )

    n_mod = len(modality_names)
    if not common_perts:
        log.warning(
            "[TabICL] No common perturbations for stacking; "
            "using uniform weights."
        )
        return (
            np.ones(n_mod, dtype=np.float32) / n_mod,
            modality_names,
        )

    # Build index for each modality
    per_mod_idx: dict[str, dict[str, int]] = {}
    for m in modality_names:
        perts = per_modality[m][split_name]["perturbations"]
        per_mod_idx[m] = {p: i for i, p in enumerate(perts)}

    # Stack predictions and targets in gene space.
    # X_stack: (n_perts * n_genes, n_modalities)
    # y_stack: (n_perts * n_genes,)
    X_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []

    for pert in common_perts:
        pert_preds: list[np.ndarray] = []
        for m in modality_names:
            idx = per_mod_idx[m][pert]
            pred_gene = np.asarray(
                per_modality[m][split_name]["mean_predictions"],
                dtype=np.float32,
            )[idx]  # (n_genes,)
            pert_preds.append(pred_gene)

        # X: (n_genes, n_modalities)
        X_pert = np.stack(pert_preds, axis=1).astype(np.float32)

        # y: (n_genes,) — true values are shared across modalities
        idx = per_mod_idx[modality_names[0]][pert]
        y_pert = np.asarray(
            per_modality[modality_names[0]][split_name][
                "true_values"
            ],
            dtype=np.float32,
        )[idx]

        X_rows.append(X_pert)
        y_rows.append(y_pert)

    X_stack = np.vstack(X_rows).astype(np.float32)
    y_stack = np.concatenate(y_rows).astype(np.float32)

    # Fit model
    if method == "ridge":
        model = Ridge(alpha=alpha, fit_intercept=False)
    elif method == "lasso":
        model = Lasso(
            alpha=alpha, fit_intercept=False, max_iter=10000
        )
    else:
        raise ValueError(f"Unknown stacking method: {method}")

    model.fit(X_stack, y_stack)
    weights = np.asarray(model.coef_, dtype=np.float32)

    log.info(
        "[TabICL] Learned %s stacking weights "
        "(alpha=%.4f, n_common_perts=%d): %s",
        method,
        alpha,
        len(common_perts),
        {m: float(weights[i]) for i, m in enumerate(modality_names)},
    )

    return weights, modality_names


def _fuse_stacking_split(
    per_modality: Mapping[str, dict[str, Any]],
    split_name: str,
    gene_index: Mapping[str, int],
    gene_matrix: np.ndarray,
    weights: np.ndarray,
    modality_order: list[str],
) -> dict[str, Any]:
    """Fuse per-modality predictions using learned stacking weights.

    Operates directly in gene space to avoid inconsistent-basis
    issues when modalities have different PCA decompositions.

    Parameters
    ----------
    per_modality
        Per-modality results with gene-space predictions.
    split_name
        Split to fuse ("val" or "test").
    gene_index
        Mapping from perturbation name to row index in gene_matrix.
    gene_matrix
        Ground truth gene expression matrix.
    weights
        Stacking weights of shape (n_modalities,).
    modality_order
        List of modality names corresponding to weight indices.

    Returns
    -------
    Fused predictions dict.
    """
    split_union = sorted(
        {
            pert
            for modality_result in per_modality.values()
            for pert in modality_result[split_name]["perturbations"]
        }
    )
    n_genes = gene_matrix.shape[1]
    if not split_union:
        return {
            "perturbations": [],
            "predictions": np.zeros(
                (0, n_genes), dtype=np.float32
            ),
            "variance_predictions": np.zeros(
                (0, n_genes), dtype=np.float32
            ),
            "true_values": np.zeros(
                (0, n_genes), dtype=np.float32
            ),
            "coverage": {},
            "n_modalities_used": np.zeros((0,), dtype=np.int64),
        }

    # Build modality index
    per_mod_idx: dict[str, dict[str, int]] = {}
    for m in per_modality:
        perts = per_modality[m][split_name]["perturbations"]
        per_mod_idx[m] = {p: i for i, p in enumerate(perts)}

    # Allocate outputs in gene space
    predictions = np.zeros(
        (len(split_union), n_genes), dtype=np.float32
    )
    variances = np.zeros(
        (len(split_union), n_genes), dtype=np.float32
    )
    true_values = np.zeros(
        (len(split_union), n_genes), dtype=np.float32
    )
    n_modalities_used = np.zeros(
        (len(split_union),), dtype=np.int64
    )
    coverage: dict[str, dict[str, Any]] = {}

    mod_to_weight_idx = {
        m: i for i, m in enumerate(modality_order)
    }

    for row_idx, pert in enumerate(split_union):
        available: list[str] = []
        available_weight_indices: list[int] = []
        pred_stack: list[np.ndarray] = []
        var_stack: list[np.ndarray] = []

        for m in modality_order:
            if m not in per_modality:
                continue
            pert_idx = per_mod_idx.get(m, {}).get(pert)
            if pert_idx is None:
                continue
            pred = np.asarray(
                per_modality[m][split_name][
                    "mean_predictions"
                ],
                dtype=np.float32,
            )[pert_idx]
            var = np.asarray(
                per_modality[m][split_name][
                    "variance_predictions"
                ],
                dtype=np.float32,
            )[pert_idx]
            available.append(m)
            available_weight_indices.append(
                mod_to_weight_idx[m]
            )
            pred_stack.append(pred)
            var_stack.append(var)

        if not pred_stack:
            continue

        # Get weights for available modalities and renormalize
        avail_weights = weights[available_weight_indices]
        weight_sum = float(np.sum(avail_weights))
        if weight_sum <= 0:
            avail_weights = np.ones_like(avail_weights)
            weight_sum = float(len(avail_weights))
        avail_weights = avail_weights / weight_sum

        pred_arr = np.stack(pred_stack, axis=0)
        var_arr = np.stack(var_stack, axis=0)

        predictions[row_idx] = np.sum(
            pred_arr * avail_weights[:, None],
            axis=0,
            dtype=np.float32,
        ).astype(np.float32)
        variances[row_idx] = np.sum(
            var_arr * avail_weights[:, None],
            axis=0,
            dtype=np.float32,
        ).astype(np.float32)

        n_modalities_used[row_idx] = len(available)
        true_values[row_idx] = gene_matrix[
            gene_index[pert]
        ].astype(np.float32)
        coverage[pert] = {
            "available_modalities": available,
            "n_available": len(available),
            "weights": {
                m: float(avail_weights[i])
                for i, m in enumerate(available)
            },
        }

    valid = n_modalities_used > 0
    return {
        "perturbations": [
            split_union[i] for i in np.flatnonzero(valid)
        ],
        "predictions": predictions[valid].astype(np.float32),
        "variance_predictions": np.clip(
            variances[valid].astype(np.float32),
            a_min=0.0,
            a_max=None,
        ),
        "true_values": true_values[valid].astype(np.float32),
        "coverage": {
            k: coverage[k]
            for k in split_union
            if k in coverage
        },
        "n_modalities_used": n_modalities_used[valid].astype(
            np.int64
        ),
    }


def _build_rna_logfc_adata(
    adata: ad.AnnData,
    perturbation_key: str,
    batch_key: str | None,
    control_label: str,
) -> ad.AnnData:
    """Replicate RNA preprocessing to produce perturbation-level logFC matrix."""
    if perturbation_key not in adata.obs:
        raise KeyError(
            f"Required obs key '{perturbation_key}' not found in input AnnData."
        )

    has_batch = bool(batch_key) and str(batch_key) in adata.obs
    if has_batch:
        key = str(batch_key)
        log.info(
            "[TabICL] Building RNA logFC with per-batch controls using batch_key='%s'",
            key,
        )
        pseudobulk = sc.get.aggregate(
            adata,
            by=[perturbation_key, key],
            func=["sum", "count_nonzero"],
        )
    else:
        if batch_key not in (None, "", "None"):
            log.warning(
                "[TabICL] batch_key='%s' not found in AnnData.obs; falling back to global-control logFC.",
                str(batch_key),
            )
        else:
            log.info(
                "[TabICL] Building RNA logFC with global control (no batch correction)."
            )
        pseudobulk = sc.get.aggregate(
            adata,
            by=[perturbation_key],
            func="mean",
        )
    if has_batch:
        pseudobulk.X = pseudobulk.layers["sum"]
        if pseudobulk.X.max() > 1000:
            sc.pp.normalize_total(pseudobulk, inplace=True)
            sc.pp.log1p(pseudobulk)
    else:
        pseudobulk.X = (
            pseudobulk.layers["mean"]
            if "mean" in pseudobulk.layers
            else pseudobulk.X
        )

    perturb_labels = pseudobulk.obs[perturbation_key].astype(str).to_numpy()
    perturb_matrix = to_dense_float32(pseudobulk.X)

    is_control = perturb_labels == control_label
    if not np.any(is_control):
        raise ValueError(
            f"Control label '{control_label}' not present in '{perturbation_key}'."
        )

    keep_rows = np.flatnonzero(~is_control)
    pert_rows = perturb_matrix[keep_rows].copy()
    pert_obs = pseudobulk.obs.iloc[keep_rows].copy()

    if has_batch:
        key = str(batch_key)
        batch_labels = pseudobulk.obs[key].astype(str).to_numpy()
        control_by_batch: dict[str, np.ndarray] = {}
        for batch in np.unique(batch_labels):
            control_rows = np.flatnonzero(is_control & (batch_labels == batch))
            if len(control_rows) != 1:
                raise ValueError(
                    f"Expected exactly one control pseudobulk row for batch '{batch}', "
                    f"found {len(control_rows)}."
                )
            control_by_batch[str(batch)] = perturb_matrix[control_rows[0]]

        pert_batches = pert_obs[key].astype(str).to_numpy()
        for i, batch in enumerate(pert_batches):
            pert_rows[i] = pert_rows[i] - control_by_batch[str(batch)]
    else:
        control_rows = np.flatnonzero(is_control)
        control_profile = np.mean(
            perturb_matrix[control_rows], axis=0, dtype=np.float32
        )
        pert_rows = pert_rows - control_profile.astype(np.float32)

    pert_pseudobulk = ad.AnnData(
        X=pert_rows,
        obs=pert_obs,
        var=pseudobulk.var.copy(),
    )
    pert_pseudobulk.obs_names = pert_obs.index.astype(str)
    pert_pseudobulk.var_names = pseudobulk.var_names.copy()

    return sc.get.aggregate(
        pert_pseudobulk,
        by=[perturbation_key],
        func=["mean"],
    )


def _build_coexpression_feature_map(
    gene_matrix: np.ndarray,
    gene_names: list[str],
    pert_labels: np.ndarray,
    gene_index: dict[str, int],
    fold_splits: dict[str, list[str]],
    control_label: str,
    n_components: int = 64,
    target_gene_col: np.ndarray | None = None,
    ntc_matrix: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute gene co-expression PCA embedding used as a modality feature.

    Runs PCA on the transpose of a (samples x genes) matrix to obtain a
    low-dimensional embedding per gene, then maps each perturbation to its
    target gene's embedding.  By default the source is the training logFC
    matrix.  When ``ntc_matrix`` is provided, PCA is run on the NTC pseudobulk
    instead (unperturbed baseline co-expression).
    """
    from sklearn.decomposition import PCA as _PCA

    if ntc_matrix is not None:
        source_matrix = ntc_matrix
        source_desc = f"ntc_pseudobulk (n_samples={ntc_matrix.shape[0]})"
    else:
        train_set = {
            normalize_perturbation_label(p, control_label)
            for p in fold_splits["train"]
        }
        train_mask = np.array(
            [p in train_set and p != control_label for p in pert_labels]
        )
        source_matrix = gene_matrix[train_mask]
        source_desc = f"train_logfc (n_samples={source_matrix.shape[0]})"

    n_comp = min(n_components, source_matrix.shape[0], source_matrix.shape[1])
    pca = _PCA(n_components=n_comp)
    gene_embeddings = pca.fit_transform(source_matrix.T)  # (n_genes, n_comp)

    gene_emb_dict = {name: gene_embeddings[i] for i, name in enumerate(gene_names)}

    # Map perturbations -> target gene embeddings
    feature_map: dict[str, np.ndarray] = {}
    for i, pert in enumerate(pert_labels):
        if pert == control_label:
            continue
        # Determine target gene
        if target_gene_col is not None:
            target = str(target_gene_col[i])
        else:
            target = pert
        if target in gene_emb_dict:
            feature_map[pert] = gene_emb_dict[target].astype(np.float32)

    log.info(
        "[coexpression] Built feature map from %s: %d/%d perturbations mapped, "
        "n_components=%d, explained_variance=%.3f",
        source_desc,
        len(feature_map),
        len(pert_labels) - 1,
        n_comp,
        float(pca.explained_variance_ratio_.sum()),
    )
    return feature_map


def _build_pickle_modality_table(
    pkl_path: str | Path,
    control_label: str,
) -> dict[str, np.ndarray]:
    """Load gene-indexed feature table from pickle and normalize index labels."""
    table = pd.read_pickle(pkl_path)
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame at {pkl_path}, got {type(table)}.")
    if table.empty:
        raise ValueError(f"Embedding pickle is empty: {pkl_path}")

    normalized_index = [
        normalize_perturbation_label(str(label), control_label) for label in table.index
    ]
    table = table.copy()
    table.index = normalized_index
    keep_mask = ~pd.Index(table.index).duplicated(keep="first")
    table = table.loc[keep_mask]
    table = table.sort_index()

    values = np.asarray(table.values, dtype=np.float32)
    return {
        str(label): values[i]
        for i, label in enumerate(table.index.astype(str).tolist())
    }


def _resolve_eval_aux_files(
    presage_data_root: Path | None, dataset_name: str, seed: int
) -> dict[str, str]:
    """Resolve optional evaluator auxiliary files from the PRESAGE data tree."""
    if presage_data_root is None:
        return {
            "geneset_file": "None",
            "perturbation_cluster_file": "None",
            "ncells_per_perturbation_file": "None",
        }
    base = presage_data_root / dataset_name
    files = {
        "geneset_file": base / "virtual.screen.genesets.json",
        "perturbation_cluster_file": base / "eval.stratification.clusters.json",
        "ncells_per_perturbation_file": base
        / f"ncells_per_perturbation_seed_{seed}.json",
    }
    return {key: str(path) if path.exists() else "None" for key, path in files.items()}


def _build_presage_evaluator(
    adata: ad.AnnData,
    perturbation_key: str,
    control_label: str,
    gene_names: list[str],
    fold_splits: Mapping[str, list[str]],
    gene_index: Mapping[str, int],
    gene_matrix: np.ndarray,
    degs: dict[str, Any],
    presage_data_root: Path | None,
    dataset_name: str,
    seed: int,
    deg_cache_dir: Path | None = None,
) -> tuple[
    PresageEvaluatorWrapper,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Build a :class:`PresageEvaluatorWrapper` and training GT.

    Encapsulates the shared adata normalisation, ctrl_mean
    computation, aux-file resolution, evaluator construction, and
    training ground-truth preparation that is duplicated across
    every model's ``fit()`` method.

    Returns
    -------
    evaluator
        Ready-to-use evaluator.
    train_eval_keys
        Perturbation keys for training GT (or *None*).
    train_eval_tgts
        Gene-space ground truth for training perts (or *None*).
    """
    single_cells = adata.copy()
    if single_cells.X.max() > 1000:
        sc.pp.normalize_total(single_cells, inplace=True)
        sc.pp.log1p(single_cells)
    single_cells.obs["gene"] = (
        single_cells.obs[perturbation_key].astype(str)
    )
    ctrl_cells = single_cells[
        single_cells.obs["gene"] == control_label
    ].copy()
    ctrl_mean = np.asarray(
        ctrl_cells.X.mean(axis=0), dtype=np.float32
    ).ravel()

    train_splits = np.array(
        [
            p
            for p in fold_splits["train"]
            if p != control_label
        ],
        dtype=object,
    )

    aux_files = _resolve_eval_aux_files(
        presage_data_root=presage_data_root,
        dataset_name=dataset_name,
        seed=seed,
    )

    evaluator = PresageEvaluatorWrapper(
        var_names=gene_names,
        degs=degs,
        ctrl_cells=ctrl_cells,
        train_splits=train_splits,
        single_cells=single_cells,
        ctrl_mean=ctrl_mean,
        dataset=dataset_name,
        seed=seed,
        geneset_file=aux_files["geneset_file"],
        perturbation_cluster_file=aux_files[
            "perturbation_cluster_file"
        ],
        ncells_per_perturbation_file=aux_files[
            "ncells_per_perturbation_file"
        ],
    )

    _train_eval_perts = [
        p
        for p in train_splits
        if p in degs and p in gene_index
    ]
    train_eval_keys: np.ndarray | None = (
        np.asarray(_train_eval_perts, dtype=object)
        if _train_eval_perts
        else None
    )
    train_eval_tgts: np.ndarray | None = (
        np.vstack(
            [
                gene_matrix[gene_index[p]]
                for p in _train_eval_perts
            ]
        ).astype(np.float32)
        if _train_eval_perts
        else None
    )

    return evaluator, train_eval_keys, train_eval_tgts


def _validate_split_disjointness(
    fold_splits: Mapping[str, list[str]],
    strict: bool,
) -> None:
    """Ensure train/val/test perturbation labels are disjoint."""
    train = set(fold_splits["train"])
    val = set(fold_splits["val"])
    test = set(fold_splits["test"])
    overlap_train_val = sorted(train & val)
    overlap_train_test = sorted(train & test)
    overlap_val_test = sorted(val & test)
    if overlap_train_val or overlap_train_test or overlap_val_test:
        msg = (
            "Detected overlap across train/val/test splits after normalization: "
            f"train_val={overlap_train_val[:10]}, "
            f"train_test={overlap_train_test[:10]}, "
            f"val_test={overlap_val_test[:10]}"
        )
        if strict:
            raise ValueError(msg)
        log.warning(msg)


def _validate_eval_payload(
    split_name: str,
    split_payload: Mapping[str, Any],
    fold_split_labels: set[str],
    train_labels: set[str],
    strict: bool,
) -> None:
    """Validate that evaluation arrays and perturbations match held-out split labels."""
    preds = np.asarray(split_payload["predictions"])
    tgts = np.asarray(split_payload["true_values"])
    perts = [str(p) for p in split_payload["perturbations"]]
    if preds.shape != tgts.shape:
        raise ValueError(
            f"{split_name} predictions/targets shape mismatch: {preds.shape} vs {tgts.shape}"
        )
    if preds.shape[0] != len(perts):
        raise ValueError(
            f"{split_name} row count mismatch between arrays and perturbation labels."
        )

    split_set = set(perts)
    leakage = sorted(split_set & train_labels)
    if leakage:
        msg = f"{split_name} contains training perturbations (first 10): {leakage[:10]}"
        if strict:
            raise ValueError(msg)
        log.warning(msg)

    invalid = sorted(split_set - fold_split_labels)
    if invalid:
        msg = f"{split_name} contains perturbations outside split labels (first 10): {invalid[:10]}"
        if strict:
            raise ValueError(msg)
        log.warning(msg)

    dropped = sorted(fold_split_labels - split_set)
    log.info(
        "[TabICL] %s eval integrity: n_eval=%d n_expected=%d n_dropped=%d n_leakage=%d",
        split_name,
        len(split_set),
        len(fold_split_labels),
        len(dropped),
        len(leakage),
    )


class TabICLMultiviewModel(BaseModel):
    """Multiview TabICL model with PRESAGE-compatible val/test evaluation."""

    def __init__(
        self,
        modality: str = "transcriptomics",
        split_json_path: str | None = None,
        split_id: int = 0,
        control_label: str = "NTC",
        perturbation_key: str = "perturbation",
        batch_key: str | None = "Batch",
        x_pca_n_components: int = 128,
        y_pca_n_components: int = 128,
        x_decomposition: str = "pca",
        y_decomposition: str = "pca",
        cross_decomposition: str = "none",
        cross_decomp_max_iter: int = 500,
        cross_decomp_tol: float = 1e-6,
        cross_decomp_scale: bool = False,
        ica_algorithm: str = "parallel",
        ica_fun: str = "logcosh",
        ica_n_seeds: int = 1,
        ica_r2_threshold: float = 0.0,
        ica_ensemble_y_values: list[int] | None = None,
        concat_modality_features: bool = False,
        concat_impute_missing: bool = True,
        use_coexpression_embedding: bool = False,
        coexpression_source: str = "train_logfc",
        scale_representation: bool = True,
        scale_genes: bool = True,
        fusion_weighting_mode: str = "none",
        stacking_alpha: float = 1.0,
        uncertainty_weight_epsilon: float = 1e-8,
        modality_pickle_paths: Mapping[str, Any] | None = None,
        tabicl_regressor: Mapping[str, Any] | DictConfig | None = None,
        presage_data_root: str
        | None = "/hpc/projects/icd.fast.ops/multpert/presage/data",
        degs_cache_dir: str | None = None,
        batch_size: int = 128,
        max_epochs: int = 1,
        accelerator: str = "auto",
        devices: str = "auto",
        log_raw_eval_metrics: bool = False,
        log_progress_every_components: int = 10,
        log_timing: bool = True,
        log_device_info: bool = True,
        strict_split_checks: bool = True,
        pct_train: float = 1.0,
        pct_train_seed: int = 42,
        train_selection: str = "random",
        geometry_seed: int = 42,
    ) -> None:
        super().__init__(modality=modality)
        self.split_json_path = (
            Path(str(split_json_path)) if split_json_path not in (None, "") else None
        )
        self.split_id = int(split_id)
        self.control_label = control_label
        self.perturbation_key = perturbation_key
        self.batch_key = str(batch_key) if batch_key not in (None, "", "None") else None
        self.x_pca_n_components = int(x_pca_n_components)
        self.y_pca_n_components = int(y_pca_n_components)
        x_decomposition = str(x_decomposition).lower()
        y_decomposition = str(y_decomposition).lower()
        if x_decomposition not in _VALID_DECOMPOSITIONS:
            raise ValueError(f"x_decomposition must be one of {_VALID_DECOMPOSITIONS}")
        if y_decomposition not in _VALID_DECOMPOSITIONS:
            raise ValueError(f"y_decomposition must be one of {_VALID_DECOMPOSITIONS}")
        self.x_decomposition = x_decomposition
        self.y_decomposition = y_decomposition
        cross_decomposition = str(cross_decomposition).lower()
        if cross_decomposition not in _VALID_CROSS_DECOMPOSITIONS:
            raise ValueError(
                f"cross_decomposition must be one of {_VALID_CROSS_DECOMPOSITIONS}"
            )
        self.cross_decomposition = cross_decomposition
        self.cross_decomp_max_iter = int(cross_decomp_max_iter)
        self.cross_decomp_tol = float(cross_decomp_tol)
        self.cross_decomp_scale = bool(cross_decomp_scale)
        ica_algorithm = str(ica_algorithm).lower()
        if ica_algorithm not in _VALID_ICA_ALGORITHMS:
            raise ValueError(
                f"ica_algorithm must be one of {_VALID_ICA_ALGORITHMS}"
            )
        self.ica_algorithm = ica_algorithm
        ica_fun = str(ica_fun).lower()
        if ica_fun not in _VALID_ICA_FUNS:
            raise ValueError(f"ica_fun must be one of {_VALID_ICA_FUNS}")
        self.ica_fun = ica_fun
        self.ica_n_seeds = max(1, int(ica_n_seeds))
        self.ica_r2_threshold = float(ica_r2_threshold)
        if ica_ensemble_y_values is not None:
            self.ica_ensemble_y_values = [int(v) for v in ica_ensemble_y_values]
        else:
            self.ica_ensemble_y_values = None
        self.concat_modality_features = bool(concat_modality_features)
        self.concat_impute_missing = bool(concat_impute_missing)
        self.use_coexpression_embedding = bool(use_coexpression_embedding)
        coexpression_source = str(coexpression_source).lower()
        if coexpression_source not in {"train_logfc", "ntc_controls"}:
            raise ValueError(
                "coexpression_source must be one of {'train_logfc', 'ntc_controls'}."
            )
        self.coexpression_source = coexpression_source
        self.scale_representation = bool(scale_representation)
        self.scale_genes = bool(scale_genes)
        fusion_weighting_mode = str(fusion_weighting_mode).lower()
        if fusion_weighting_mode not in {
            "none",
            "global",
            "variance_modulated",
            "ridge_stacking",
            "lasso_stacking",
        }:
            raise ValueError(
                "fusion_weighting_mode must be one of "
                "{'none', 'global', 'variance_modulated', 'ridge_stacking', 'lasso_stacking'}."
            )
        if (
            cross_decomposition in ("pls", "cca")
            and fusion_weighting_mode in {"ridge_stacking", "lasso_stacking"}
        ):
            log.warning(
                "[TabICL] %s cross-decomposition is incompatible with stacking fusion "
                "(each modality has different Y-score basis). Falling back to equal-weight fusion.",
                cross_decomposition.upper(),
            )
            fusion_weighting_mode = "none"
        self.fusion_weighting_mode = fusion_weighting_mode
        self.stacking_alpha = float(stacking_alpha)
        self.uncertainty_weight_epsilon = float(uncertainty_weight_epsilon)
        self.modality_pickle_paths = self._coerce_modality_mapping(
            modality_pickle_paths
        )
        self.batch_size = int(batch_size)
        self._tabicl_regressor_config = self._coerce_tabicl_regressor_config(
            tabicl_regressor
        )
        self.n_estimators = int(self._tabicl_regressor_config["n_estimators"])
        self.norm_methods = self._tabicl_regressor_config["norm_methods"]
        self.feat_shuffle_method = str(
            self._tabicl_regressor_config["feat_shuffle_method"]
        )
        self.outlier_threshold = float(
            self._tabicl_regressor_config["outlier_threshold"]
        )
        self.tabicl_batch_size = self._tabicl_regressor_config["batch_size"]
        self.model_path = self._tabicl_regressor_config["model_path"]
        self.allow_auto_download = bool(
            self._tabicl_regressor_config["allow_auto_download"]
        )
        self.checkpoint_version = str(
            self._tabicl_regressor_config["checkpoint_version"]
        )
        self.device = self._tabicl_regressor_config["device"]
        self.use_amp = self._tabicl_regressor_config["use_amp"]
        self.use_fa3 = self._tabicl_regressor_config["use_fa3"]
        self.offload_mode = self._tabicl_regressor_config["offload_mode"]
        self.disk_offload_dir = self._tabicl_regressor_config["disk_offload_dir"]
        self.random_state = self._tabicl_regressor_config["random_state"]
        self.n_jobs = self._tabicl_regressor_config["n_jobs"]
        self.verbose = bool(self._tabicl_regressor_config["verbose"])
        self.inference_config = self._tabicl_regressor_config["inference_config"]
        self.presage_data_root = (
            Path(str(presage_data_root))
            if presage_data_root not in (None, "None", "")
            else None
        )
        self.degs_cache_dir = (
            Path(str(degs_cache_dir))
            if degs_cache_dir not in (None, "None", "")
            else None
        )
        self.max_epochs = int(max_epochs)
        self.accelerator = accelerator
        self.devices = devices
        self.log_raw_eval_metrics = bool(log_raw_eval_metrics)
        self.log_progress_every_components = max(1, int(log_progress_every_components))
        self.log_timing = bool(log_timing)
        self.log_device_info = bool(log_device_info)
        self.strict_split_checks = bool(strict_split_checks)
        self.pct_train = float(pct_train)
        self.pct_train_seed = int(pct_train_seed)
        train_selection = str(train_selection).lower()
        if train_selection not in _VALID_TRAIN_SELECTIONS:
            raise ValueError(
                f"train_selection must be one of {_VALID_TRAIN_SELECTIONS}"
            )
        self.train_selection = train_selection
        self.geometry_seed = int(geometry_seed)
        self._last_run_payload: dict[str, Any] | None = None

    @staticmethod
    def _coerce_modality_mapping(
        mapping: Mapping[str, Any] | DictConfig | None,
    ) -> dict[str, str]:
        if mapping is None:
            return {}
        if isinstance(mapping, DictConfig):
            resolved = OmegaConf.to_container(mapping, resolve=True)
        else:
            resolved = dict(mapping)
        if not isinstance(resolved, dict):
            raise TypeError("modality_pickle_paths must resolve to a mapping.")
        out: dict[str, str] = {}
        for key, value in resolved.items():
            out[str(key)] = str(value)
        return out

    @classmethod
    def _coerce_tabicl_regressor_config(
        cls,
        config: Mapping[str, Any] | DictConfig | None,
    ) -> dict[str, Any]:
        if config is None:
            resolved: dict[str, Any] = {}
        elif isinstance(config, DictConfig):
            container = OmegaConf.to_container(config, resolve=True)
            if not isinstance(container, dict):
                raise TypeError("tabicl_regressor must resolve to a mapping.")
            resolved = dict(container)
        else:
            resolved = dict(config)

        unknown = sorted(set(resolved) - set(TABICL_REGRESSOR_DEFAULTS))
        if unknown:
            raise ValueError(f"Unknown tabicl_regressor keys: {unknown}")

        merged = {**TABICL_REGRESSOR_DEFAULTS, **resolved}
        merged["n_estimators"] = int(merged["n_estimators"])
        merged["norm_methods"] = cls._coerce_norm_methods(merged["norm_methods"])
        merged["feat_shuffle_method"] = str(merged["feat_shuffle_method"])
        merged["outlier_threshold"] = float(merged["outlier_threshold"])
        merged["batch_size"] = (
            None if merged["batch_size"] is None else int(merged["batch_size"])
        )
        merged["model_path"] = (
            str(merged["model_path"])
            if merged["model_path"] not in (None, "", "None")
            else None
        )
        merged["allow_auto_download"] = bool(merged["allow_auto_download"])
        merged["checkpoint_version"] = str(merged["checkpoint_version"])
        merged["disk_offload_dir"] = (
            str(merged["disk_offload_dir"])
            if merged["disk_offload_dir"] not in (None, "", "None")
            else None
        )
        merged["random_state"] = (
            None if merged["random_state"] is None else int(merged["random_state"])
        )
        merged["n_jobs"] = None if merged["n_jobs"] is None else int(merged["n_jobs"])
        merged["verbose"] = bool(merged["verbose"])
        merged["inference_config"] = cls._coerce_inference_config(
            merged["inference_config"]
        )
        return merged

    @staticmethod
    def _coerce_norm_methods(
        norm_methods: str | list[str] | None,
    ) -> str | list[str] | None:
        if norm_methods is None:
            return None
        if isinstance(norm_methods, str):
            return norm_methods
        return [str(x) for x in norm_methods]

    @staticmethod
    def _coerce_inference_config(
        inference_config: Mapping[str, Any] | DictConfig | None,
    ) -> dict[str, Any] | None:
        if inference_config is None:
            return None
        if isinstance(inference_config, DictConfig):
            resolved = OmegaConf.to_container(inference_config, resolve=True)
        else:
            resolved = dict(inference_config)
        if not isinstance(resolved, dict):
            raise TypeError("inference_config must resolve to a mapping.")
        return {str(k): v for k, v in resolved.items()}

    def _tabicl_regressor_kwargs(self) -> dict[str, Any]:
        return dict(self._tabicl_regressor_config)

    def _make_regressor(self) -> Any:
        """Create a regressor instance. Override in subclasses for different backends."""
        return TabICLRegressor(**self._tabicl_regressor_kwargs())

    def _fit_regressor(self, reg: Any, X: np.ndarray, y: np.ndarray) -> None:
        """Fit regressor on one target component. Override for different APIs."""
        reg.fit(X, y, kv_cache=True)

    def _predict_regressor(
        self, reg: Any, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict mean and variance for one component. Override for different APIs."""
        bundled = reg.predict(X, output_type=["mean", "variance"])
        mean = np.asarray(bundled["mean"], dtype=np.float32).reshape(-1)
        variance = np.asarray(bundled["variance"], dtype=np.float32).reshape(-1)
        return mean, variance

    def _prepare_adata_from_datamodule(self, datamodule: Any) -> ad.AnnData:
        if getattr(datamodule, "adata_rna", None) is not None:
            adata = datamodule.adata_rna.copy()
        elif getattr(datamodule, "data_file_path", None):
            path = Path(str(datamodule.data_file_path))
            adata = (
                ad.read_zarr(path)
                if path.is_dir() or path.suffix == ".zarr"
                else ad.read_h5ad(path)
            )
        else:
            raise ValueError(
                "Datamodule must expose `adata_rna` or `data_file_path` for TabICL multiview."
            )

        perturbation_col = getattr(
            datamodule, "perturbation_col", self.perturbation_key
        )
        if perturbation_col not in adata.obs:
            raise KeyError(
                f"Missing perturbation column '{perturbation_col}' in AnnData."
            )
        adata.obs[self.perturbation_key] = (
            adata.obs[perturbation_col]
            .astype(str)
            .map(lambda x: normalize_perturbation_label(x, self.control_label))
        )
        if self.control_label not in set(
            adata.obs[self.perturbation_key].astype(str).tolist()
        ):
            raise ValueError(
                f"Control label '{self.control_label}' missing in provided AnnData."
            )
        return adata

    def _extract_ntc_matrix(self, adata: ad.AnnData) -> np.ndarray:
        """Return NTC (control) rows as a dense (n_ntc, n_genes) matrix."""
        pert_col = adata.obs[self.perturbation_key].astype(str)
        mask = (pert_col == self.control_label).to_numpy()
        if not mask.any():
            raise ValueError(
                f"coexpression_source='ntc_controls' requires control rows "
                f"labeled '{self.control_label}' in AnnData."
            )
        return to_dense_float32(adata[mask].X)

    def _fps_select(
        self,
        train_labels: list[str],
        gene_matrix: np.ndarray,
        gene_index: Mapping[str, int],
        n_keep: int,
        n_pca: int = 16,
    ) -> list[str]:
        """Farthest-point sampling on pseudobulk effect vectors."""
        if n_keep >= len(train_labels):
            return sorted(train_labels)
        effects = np.vstack(
            [gene_matrix[gene_index[p]] for p in train_labels]
        ).astype(np.float32)
        max_pca = min(int(n_pca), effects.shape[0] - 1, effects.shape[1])
        if max_pca >= 2:
            effects_scaled = StandardScaler().fit_transform(effects)
            effects_reduced = PCA(
                n_components=max_pca, random_state=42
            ).fit_transform(effects_scaled)
        else:
            effects_reduced = effects
        norms = np.linalg.norm(effects_reduced, axis=1)
        first_idx = int(np.argmax(norms))
        selected_mask = np.zeros(len(train_labels), dtype=bool)
        selected_mask[first_idx] = True
        min_dists = np.linalg.norm(
            effects_reduced - effects_reduced[first_idx], axis=1
        )
        for _ in range(n_keep - 1):
            masked = np.where(selected_mask, -np.inf, min_dists)
            next_idx = int(np.argmax(masked))
            selected_mask[next_idx] = True
            new_dists = np.linalg.norm(
                effects_reduced - effects_reduced[next_idx], axis=1
            )
            min_dists = np.minimum(min_dists, new_dists)
        return sorted(
            [train_labels[i] for i in range(len(train_labels)) if selected_mask[i]]
        )

    def _fit_single_modality(
        self,
        modality_name: str,
        feature_map: Mapping[str, np.ndarray],
        fold_splits: dict[str, list[str]],
        gene_index: Mapping[str, int],
        gene_matrix: np.ndarray,
        ica_random_state: int = 42,
        y_pca_override: int | None = None,
    ) -> dict[str, Any]:
        modality_start = time.perf_counter()
        available = set(feature_map.keys()) & set(gene_index.keys())
        split_labels = _split_labels_for_modality(
            split_labels=fold_splits,
            available_labels=available,
            control_label=self.control_label,
        )
        log.info(
            "[TabICL][%s] overlap counts: train=%d val=%d test=%d (available=%d)",
            modality_name,
            len(split_labels["train"]),
            len(split_labels["val"]),
            len(split_labels["test"]),
            len(available),
        )
        train_labels = split_labels["train"]
        if self.pct_train < 1.0:
            n_keep = max(1, int(len(train_labels) * self.pct_train))
            if self.train_selection == "fps_effect":
                train_labels = self._fps_select(
                    train_labels, gene_matrix, gene_index, n_keep
                )
            else:
                rng = np.random.RandomState(self.pct_train_seed)
                train_labels = sorted(
                    rng.choice(train_labels, size=n_keep, replace=False)
                )
            log.info(
                "[TabICL][%s] pct_train=%.2f (%s): subsampled %d -> %d train perturbations",
                modality_name,
                self.pct_train,
                self.train_selection,
                len(split_labels["train"]),
                len(train_labels),
            )
        if not train_labels:
            raise ValueError("No train perturbations available for this modality.")

        x_train = np.vstack([feature_map[p] for p in train_labels]).astype(np.float32)
        y_train = np.vstack([gene_matrix[gene_index[p]] for p in train_labels]).astype(
            np.float32
        )

        max_valid_x = min(x_train.shape[0], x_train.shape[1])
        max_valid_y = min(y_train.shape[0], y_train.shape[1])
        if max_valid_x <= 1 or max_valid_y <= 1:
            raise ValueError("Insufficient train samples/features for PCA + TabICL.")
        x_effective_components = min(int(self.x_pca_n_components), int(max_valid_x))
        y_pca_target = int(y_pca_override) if y_pca_override is not None else int(self.y_pca_n_components)
        if self.y_decomposition == "none":
            y_effective_components = y_train.shape[1]  # all genes, no reduction
        else:
            y_effective_components = min(y_pca_target, int(max_valid_y))
        x_padding_applied = x_effective_components < int(self.x_pca_n_components)
        log.info(
            "[TabICL][%s] feature_dim=%d train_n=%d x_%s(requested=%d,effective=%d,padded=%s) y_%s(requested=%d,effective=%d)",
            modality_name,
            x_train.shape[1],
            x_train.shape[0],
            self.x_decomposition,
            int(self.x_pca_n_components),
            x_effective_components,
            x_padding_applied,
            self.y_decomposition,
            y_pca_target,
            y_effective_components,
        )

        rep_scaler = StandardScaler() if self.scale_representation else None
        gene_scaler = StandardScaler() if self.scale_genes else None

        x_train_scaled = (
            rep_scaler.fit_transform(x_train) if rep_scaler is not None else x_train
        )
        y_train_scaled = (
            gene_scaler.fit_transform(y_train) if gene_scaler is not None else y_train
        )

        rep_pca = _make_decomposition(
            self.x_decomposition,
            x_effective_components,
            ica_algorithm=self.ica_algorithm,
            ica_fun=self.ica_fun,
            geometry_seed=self.geometry_seed,
        )

        # NMF requires non-negative input; shift per-feature if needed.
        x_nmf_shift: np.ndarray | None = None
        y_nmf_shift: np.ndarray | None = None
        cross_decomp: PLSRegression | CCA | None = None

        x_for_decomp = x_train_scaled
        if self.x_decomposition == "nmf":
            x_for_decomp, x_nmf_shift = _shift_nonneg(x_train_scaled)

        if self.cross_decomposition in ("pls", "cca"):
            CrossDecompClass = PLSRegression if self.cross_decomposition == "pls" else CCA

            # CCA constraint: n_components <= min(n_samples, n_features, n_targets)
            if self.cross_decomposition == "cca":
                cca_max = min(
                    x_for_decomp.shape[0], x_for_decomp.shape[1], y_train_scaled.shape[1]
                )
                if y_effective_components > cca_max:
                    log.warning(
                        "[TabICL] CCA n_components capped from %d to %d "
                        "(min of n_samples=%d, n_features=%d, n_targets=%d)",
                        y_effective_components,
                        cca_max,
                        x_for_decomp.shape[0],
                        x_for_decomp.shape[1],
                        y_train_scaled.shape[1],
                    )
                    y_effective_components = cca_max

            cross_decomp = CrossDecompClass(
                n_components=y_effective_components,
                scale=self.cross_decomp_scale,
                max_iter=self.cross_decomp_max_iter,
                tol=self.cross_decomp_tol,
            )
            cross_decomp.fit(x_for_decomp, y_train_scaled)

            # Use sklearn's transform(X, Y) → (X_scores, Y_scores)
            x_train_pca_raw, y_train_pca = cross_decomp.transform(
                x_for_decomp, y_train_scaled
            )
            y_train_pca = y_train_pca.astype(np.float32)
            gene_pca = cross_decomp  # unified reference for inverse transform
        else:
            gene_pca = _make_decomposition(
                self.y_decomposition,
                y_effective_components,
                ica_algorithm=self.ica_algorithm,
                ica_fun=self.ica_fun,
                random_state=ica_random_state,
                geometry_seed=self.geometry_seed,
            )
            y_for_decomp = y_train_scaled
            if self.y_decomposition == "nmf":
                y_for_decomp, y_nmf_shift = _shift_nonneg(y_train_scaled)
            x_train_pca_raw = rep_pca.fit_transform(x_for_decomp)
            y_train_pca = gene_pca.fit_transform(y_for_decomp)
        x_requested_components = int(self.x_pca_n_components)

        # Keep X embedding width consistent across modalities by zero-padding
        # when effective PCA dimensionality is below the requested size.
        def _pad_x_pca(x_pca: np.ndarray) -> np.ndarray:
            if x_pca.shape[1] == x_requested_components:
                return x_pca.astype(np.float32)
            if x_pca.shape[1] > x_requested_components:
                return x_pca[:, :x_requested_components].astype(np.float32)
            return np.pad(
                x_pca,
                ((0, 0), (0, x_requested_components - x_pca.shape[1])),
                mode="constant",
                constant_values=0.0,
            ).astype(np.float32)

        x_train_pca = _pad_x_pca(x_train_pca_raw)
        # Train perturbations are context only for TabICL ICL.
        # We only produce predictions for held-out query splits.
        split_tables: dict[str, dict[str, Any]] = {}
        split_payloads: dict[str, dict[str, Any]] = {}
        for split_name in ("val", "test"):
            labels = split_labels[split_name]
            if not labels:
                split_tables[split_name] = {
                    "perturbations": [],
                    "predictions": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                    "mean_predictions": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                    "variance_predictions": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                    "true_values": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                    # PCA-space arrays for stacking fusion
                    "mean_pca": np.zeros((0, y_effective_components), dtype=np.float32),
                    "variance_pca": np.zeros(
                        (0, y_effective_components), dtype=np.float32
                    ),
                    "true_pca": np.zeros((0, y_effective_components), dtype=np.float32),
                }
                continue

            # Query split data is projected with the same preprocessing/PCA fit on train context.
            x_query = np.vstack([feature_map[p] for p in labels]).astype(np.float32)
            y_true = np.vstack([gene_matrix[gene_index[p]] for p in labels]).astype(
                np.float32
            )
            x_query_scaled = (
                rep_scaler.transform(x_query) if rep_scaler is not None else x_query
            )
            if x_nmf_shift is not None:
                x_query_scaled = np.maximum(
                    x_query_scaled + x_nmf_shift[None, :], 0.0
                ).astype(np.float32)
            # Also project true values to decomposition space for stacking
            y_true_scaled = (
                gene_scaler.transform(y_true) if gene_scaler is not None else y_true
            )

            if self.cross_decomposition in ("pls", "cca"):
                x_scores, y_scores = cross_decomp.transform(
                    x_query_scaled, y_true_scaled
                )
                x_query_pca = _pad_x_pca(x_scores)
                y_true_pca = y_scores.astype(np.float32)
            else:
                x_query_pca = _pad_x_pca(rep_pca.transform(x_query_scaled))
                if y_nmf_shift is not None:
                    y_true_scaled = np.maximum(
                        y_true_scaled + y_nmf_shift[None, :], 0.0
                    ).astype(np.float32)
                y_true_pca = gene_pca.transform(y_true_scaled).astype(np.float32)
            split_payloads[split_name] = {
                "labels": labels,
                "y_true": y_true,
                "y_true_pca": y_true_pca,
                "x_query_pca": x_query_pca,
                "mean_pca": np.zeros(
                    (len(labels), y_effective_components), dtype=np.float32
                ),
                "variance_pca": np.zeros(
                    (len(labels), y_effective_components), dtype=np.float32
                ),
            }

        # Fit one regressor per target PCA component once on train context,
        # then reuse it for val/test query predictions.
        reg = self._make_regressor()
        for target_idx in range(y_effective_components):
            self._fit_regressor(reg, x_train_pca, y_train_pca[:, target_idx].ravel())
            for payload in split_payloads.values():
                mean_pred, variance_pred = self._predict_regressor(
                    reg, payload["x_query_pca"]
                )
                payload["mean_pca"][:, target_idx] = mean_pred
                payload["variance_pca"][:, target_idx] = np.clip(
                    variance_pred, a_min=0.0, a_max=None
                )

            done = target_idx + 1
            if (
                done % self.log_progress_every_components == 0
                or done == y_effective_components
            ):
                log.info(
                    "[TabICL][%s] fitted context %d/%d PCA components; predicted val/test queries",
                    modality_name,
                    done,
                    y_effective_components,
                )

        # R² component selection: zero out poorly-predicted components
        if (
            self.ica_r2_threshold > 0
            and self.cross_decomposition not in ("pls", "cca")
            and "val" in split_payloads
        ):
            y_train_pca_mean = y_train_pca.mean(axis=0).astype(np.float32)
            n_filtered = 0
            val_pl = split_payloads["val"]
            for comp_idx in range(y_effective_components):
                y_true_comp = val_pl["y_true_pca"][:, comp_idx]
                y_pred_comp = val_pl["mean_pca"][:, comp_idx]
                ss_res = float(np.sum(np.square(y_true_comp - y_pred_comp)))
                ss_tot = float(np.sum(np.square(y_true_comp - y_true_comp.mean())))
                r2 = 1.0 - ss_res / (ss_tot + 1e-10)
                if r2 < self.ica_r2_threshold:
                    n_filtered += 1
                    for pl in split_payloads.values():
                        pl["mean_pca"][:, comp_idx] = y_train_pca_mean[comp_idx]
                        pl["variance_pca"][:, comp_idx] = 0.0
            if n_filtered:
                log.info(
                    "[TabICL][%s] R² component filter: zeroed %d/%d components (threshold=%.3f)",
                    modality_name,
                    n_filtered,
                    y_effective_components,
                    self.ica_r2_threshold,
                )

        for split_name, payload in split_payloads.items():
            # Inverse project decomposition-space predictions back to gene-expression space.
            if self.cross_decomposition in ("pls", "cca"):
                mean_gene_scaled = _cross_decomp_y_inverse_transform(
                    cross_decomp, payload["mean_pca"]
                )
            else:
                mean_gene_scaled = gene_pca.inverse_transform(payload["mean_pca"])
                if y_nmf_shift is not None:
                    mean_gene_scaled = mean_gene_scaled - y_nmf_shift[None, :]
            mean_gene = (
                gene_scaler.inverse_transform(mean_gene_scaled)
                if gene_scaler is not None
                else mean_gene_scaled
            )

            # Approximate gene-level predictive variance from component-wise variances.
            if isinstance(gene_pca, _IdentityDecomposition):
                variance_gene_scaled = np.asarray(
                    payload["variance_pca"], dtype=np.float32
                )
            else:
                components_sq = np.square(_reconstruction_components(gene_pca))
                variance_gene_scaled = (
                    np.asarray(payload["variance_pca"], dtype=np.float32)
                    @ components_sq
                )
            if gene_scaler is not None and hasattr(gene_scaler, "scale_"):
                scale_sq = np.square(np.asarray(gene_scaler.scale_, dtype=np.float32))
                variance_gene = variance_gene_scaled * scale_sq[None, :]
            else:
                variance_gene = variance_gene_scaled

            split_tables[split_name] = {
                "perturbations": payload["labels"],
                "predictions": mean_gene.astype(np.float32),
                "mean_predictions": mean_gene.astype(np.float32),
                "variance_predictions": np.clip(
                    variance_gene.astype(np.float32), a_min=0.0, a_max=None
                ),
                "true_values": payload["y_true"].astype(np.float32),
                # PCA-space predictions for stacking fusion
                "mean_pca": payload["mean_pca"].astype(np.float32),
                "variance_pca": payload["variance_pca"].astype(np.float32),
                "true_pca": payload["y_true_pca"].astype(np.float32),
            }
            log.info(
                "[TabICL][%s][%s] complete: n_perturbations=%d",
                modality_name,
                split_name,
                len(payload["labels"]),
            )

        elapsed = time.perf_counter() - modality_start
        if self.log_timing:
            log.info("[TabICL][%s] modality elapsed %.1fs", modality_name, elapsed)

        return {
            "available_perturbations": sorted(available),
            "split_tables": split_tables,
            "split_counts": {k: len(v) for k, v in split_labels.items()},
            "x_pca_requested_components": int(self.x_pca_n_components),
            "x_pca_effective_components": int(x_effective_components),
            "x_pca_padding_applied": bool(x_padding_applied),
            "y_pca_requested_components": y_pca_target,
            "y_pca_effective_components": int(y_effective_components),
            # Decomposition transformers for stacking inverse transform
            "gene_pca": gene_pca,
            "gene_scaler": gene_scaler,
            "y_nmf_shift": y_nmf_shift,
            "cross_decomp": cross_decomp,
        }

    def _fit_concatenated(
        self,
        feature_maps: dict[str, dict[str, np.ndarray]],
        fold_splits: dict[str, list[str]],
        gene_index: dict[str, int],
        gene_matrix: np.ndarray,
    ) -> dict[str, dict[str, Any]]:
        """Fit with concatenated per-modality features (single TabICL)."""
        concat_start = time.perf_counter()
        # Build per-modality availability and union/intersection
        per_mod_avail: dict[str, set[str]] = {}
        any_avail: set[str] = set()
        all_avail: set[str] | None = None
        for mod_name, fm in feature_maps.items():
            mod_perts = set(fm.keys()) & set(gene_index.keys())
            per_mod_avail[mod_name] = mod_perts
            any_avail |= mod_perts
            all_avail = mod_perts if all_avail is None else all_avail & mod_perts

        if self.concat_impute_missing:
            usable = any_avail  # union: keep all, impute missing
        else:
            usable = all_avail or set()  # intersection: original behavior
        if not usable:
            raise ValueError("No perturbations found in modalities.")

        split_labels: dict[str, list[str]] = {}
        for sn in ("train", "val", "test"):
            normalized = _normalize_labels(list(fold_splits[sn]), self.control_label)
            split_labels[sn] = sorted(set(normalized) & usable)

        train_labels = split_labels["train"]
        if self.pct_train < 1.0:
            n_keep = max(1, int(len(train_labels) * self.pct_train))
            if self.train_selection == "fps_effect":
                train_labels = self._fps_select(
                    train_labels, gene_matrix, gene_index, n_keep
                )
            else:
                rng = np.random.RandomState(self.pct_train_seed)
                train_labels = sorted(
                    rng.choice(train_labels, size=n_keep, replace=False)
                )
            log.info(
                "[TabICL][concat] pct_train=%.2f (%s): subsampled %d -> %d train perturbations",
                self.pct_train,
                self.train_selection,
                len(split_labels["train"]),
                len(train_labels),
            )
        if not train_labels:
            raise ValueError("No common train perturbations for concat mode.")
        log.info(
            "[TabICL][concat] common perturbations: train=%d val=%d test=%d",
            len(train_labels),
            len(split_labels["val"]),
            len(split_labels["test"]),
        )

        y_train = np.vstack(
            [gene_matrix[gene_index[p]] for p in train_labels]
        ).astype(np.float32)
        gene_scaler = StandardScaler() if self.scale_genes else None
        y_train_scaled = (
            gene_scaler.fit_transform(y_train) if gene_scaler is not None else y_train
        )

        # Per-modality X decomposition + concatenation
        mod_names = sorted(feature_maps.keys())
        modality_decomps: dict[str, tuple[Any, Any, np.ndarray | None, int]] = {}
        x_train_parts: list[np.ndarray] = []

        for mod_name in mod_names:
            fm = feature_maps[mod_name]
            avail = per_mod_avail[mod_name]
            avail_train = [p for p in train_labels if p in avail]
            x_mod_fit = np.vstack(
                [fm[p] for p in avail_train]
            ).astype(np.float32)
            scaler = StandardScaler() if self.scale_representation else None
            x_scaled = (
                scaler.fit_transform(x_mod_fit) if scaler is not None else x_mod_fit
            )
            rank = min(
                self.x_pca_n_components, x_scaled.shape[0], x_scaled.shape[1]
            )
            nmf_shift: np.ndarray | None = None
            x_for_decomp = x_scaled
            if self.x_decomposition == "nmf":
                x_for_decomp, nmf_shift = _shift_nonneg(x_scaled)
            decomp = _make_decomposition(
                self.x_decomposition, rank, geometry_seed=self.geometry_seed
            )
            x_decomposed = decomp.fit_transform(x_for_decomp)
            # Build full train matrix — zero-fill for missing (= mean in PCA space)
            avail_set = set(avail_train)
            x_train_mod = np.zeros(
                (len(train_labels), rank), dtype=np.float32
            )
            decomp_idx = 0
            for row_idx, p in enumerate(train_labels):
                if p in avail_set:
                    x_train_mod[row_idx] = x_decomposed[decomp_idx]
                    decomp_idx += 1
            n_imputed = len(train_labels) - len(avail_train)
            x_train_parts.append(x_train_mod)
            modality_decomps[mod_name] = (decomp, scaler, nmf_shift, rank)
            log.info(
                "[TabICL][concat] %s: feature_dim=%d → rank=%d, imputed=%d/%d",
                mod_name,
                x_mod_fit.shape[1],
                rank,
                n_imputed,
                len(train_labels),
            )

        x_train_concat = np.hstack(x_train_parts).astype(np.float32)
        log.info(
            "[TabICL][concat] total X dim: %d (from %d modalities)",
            x_train_concat.shape[1],
            len(mod_names),
        )

        # Y decomposition
        if self.y_decomposition == "none":
            y_eff = y_train_scaled.shape[1]  # all genes, no reduction
        else:
            y_eff = min(
                self.y_pca_n_components,
                y_train_scaled.shape[0],
                y_train_scaled.shape[1],
            )
        gene_pca = _make_decomposition(
            self.y_decomposition,
            y_eff,
            ica_algorithm=self.ica_algorithm,
            ica_fun=self.ica_fun,
            geometry_seed=self.geometry_seed,
        )
        y_for_decomp = y_train_scaled
        y_nmf_shift: np.ndarray | None = None
        if self.y_decomposition == "nmf":
            y_for_decomp, y_nmf_shift = _shift_nonneg(y_train_scaled)
        y_train_pca = gene_pca.fit_transform(y_for_decomp)

        # Build query data
        split_payloads: dict[str, dict[str, Any]] = {}
        for split_name in ("val", "test"):
            labels = split_labels[split_name]
            if not labels:
                continue
            x_parts: list[np.ndarray] = []
            for mod_name in mod_names:
                fm = feature_maps[mod_name]
                decomp_m, scaler_m, shift_m, rank_m = modality_decomps[mod_name]
                avail = per_mod_avail[mod_name]
                avail_labels = [p for p in labels if p in avail]
                if avail_labels:
                    x_mod = np.vstack(
                        [fm[p] for p in avail_labels]
                    ).astype(np.float32)
                    x_sc = (
                        scaler_m.transform(x_mod)
                        if scaler_m is not None
                        else x_mod
                    )
                    if shift_m is not None:
                        x_sc = np.maximum(
                            x_sc + shift_m[None, :], 0.0
                        ).astype(np.float32)
                    x_decomposed = decomp_m.transform(x_sc).astype(np.float32)
                    avail_set = set(avail_labels)
                    x_mod_full = np.zeros(
                        (len(labels), rank_m), dtype=np.float32
                    )
                    decomp_idx = 0
                    for row_idx, p in enumerate(labels):
                        if p in avail_set:
                            x_mod_full[row_idx] = x_decomposed[decomp_idx]
                            decomp_idx += 1
                    x_parts.append(x_mod_full)
                else:
                    x_parts.append(
                        np.zeros((len(labels), rank_m), dtype=np.float32)
                    )
            x_concat = np.hstack(x_parts).astype(np.float32)
            y_true = np.vstack(
                [gene_matrix[gene_index[p]] for p in labels]
            ).astype(np.float32)
            y_true_scaled = (
                gene_scaler.transform(y_true)
                if gene_scaler is not None
                else y_true
            )
            y_ts = y_true_scaled
            if y_nmf_shift is not None:
                y_ts = np.maximum(y_ts + y_nmf_shift[None, :], 0.0).astype(
                    np.float32
                )
            y_true_pca = gene_pca.transform(y_ts).astype(np.float32)
            split_payloads[split_name] = {
                "labels": labels,
                "y_true": y_true,
                "y_true_pca": y_true_pca,
                "x_query": x_concat,
                "mean_pca": np.zeros((len(labels), y_eff), dtype=np.float32),
                "variance_pca": np.zeros(
                    (len(labels), y_eff), dtype=np.float32
                ),
            }

        # Regressor loop
        reg = self._make_regressor()
        for target_idx in range(y_eff):
            self._fit_regressor(
                reg, x_train_concat, y_train_pca[:, target_idx].ravel()
            )
            for payload in split_payloads.values():
                mean_pred, variance_pred = self._predict_regressor(
                    reg, payload["x_query"]
                )
                payload["mean_pca"][:, target_idx] = mean_pred
                payload["variance_pca"][:, target_idx] = np.clip(
                    variance_pred, a_min=0.0, a_max=None
                )
            done = target_idx + 1
            if (
                done % self.log_progress_every_components == 0
                or done == y_eff
            ):
                log.info(
                    "[TabICL][concat] fitted %d/%d components", done, y_eff
                )

        # R² component filtering
        if self.ica_r2_threshold > 0 and "val" in split_payloads:
            y_train_pca_mean = y_train_pca.mean(axis=0).astype(np.float32)
            n_filtered = 0
            val_pl = split_payloads["val"]
            for comp_idx in range(y_eff):
                y_true_c = val_pl["y_true_pca"][:, comp_idx]
                y_pred_c = val_pl["mean_pca"][:, comp_idx]
                ss_res = float(np.sum(np.square(y_true_c - y_pred_c)))
                ss_tot = float(np.sum(np.square(y_true_c - y_true_c.mean())))
                r2 = 1.0 - ss_res / (ss_tot + 1e-10)
                if r2 < self.ica_r2_threshold:
                    n_filtered += 1
                    for pl in split_payloads.values():
                        pl["mean_pca"][:, comp_idx] = y_train_pca_mean[comp_idx]
                        pl["variance_pca"][:, comp_idx] = 0.0
            if n_filtered:
                log.info(
                    "[TabICL][concat] R² filter: zeroed %d/%d components (threshold=%.3f)",
                    n_filtered,
                    y_eff,
                    self.ica_r2_threshold,
                )

        # Inverse transform
        n_genes = gene_matrix.shape[1]
        split_tables: dict[str, dict[str, Any]] = {}
        for split_name in ("val", "test"):
            if split_name not in split_payloads:
                split_tables[split_name] = {
                    "perturbations": [],
                    "predictions": np.zeros((0, n_genes), dtype=np.float32),
                    "mean_predictions": np.zeros((0, n_genes), dtype=np.float32),
                    "variance_predictions": np.zeros(
                        (0, n_genes), dtype=np.float32
                    ),
                    "true_values": np.zeros((0, n_genes), dtype=np.float32),
                }
                continue
            payload = split_payloads[split_name]
            mean_gene_scaled = gene_pca.inverse_transform(payload["mean_pca"])
            if y_nmf_shift is not None:
                mean_gene_scaled = mean_gene_scaled - y_nmf_shift[None, :]
            mean_gene = (
                gene_scaler.inverse_transform(mean_gene_scaled)
                if gene_scaler is not None
                else mean_gene_scaled
            )
            if isinstance(gene_pca, _IdentityDecomposition):
                var_gene_scaled = payload["variance_pca"].astype(np.float32)
            else:
                components_sq = np.square(_reconstruction_components(gene_pca))
                var_gene_scaled = (
                    payload["variance_pca"].astype(np.float32) @ components_sq
                )
            if gene_scaler is not None and hasattr(gene_scaler, "scale_"):
                scale_sq = np.square(
                    np.asarray(gene_scaler.scale_, dtype=np.float32)
                )
                var_gene = var_gene_scaled * scale_sq[None, :]
            else:
                var_gene = var_gene_scaled
            split_tables[split_name] = {
                "perturbations": payload["labels"],
                "predictions": mean_gene.astype(np.float32),
                "mean_predictions": mean_gene.astype(np.float32),
                "variance_predictions": np.clip(
                    var_gene.astype(np.float32), a_min=0.0, a_max=None
                ),
                "true_values": payload["y_true"].astype(np.float32),
            }
            log.info(
                "[TabICL][concat][%s] complete: n_perturbations=%d",
                split_name,
                len(payload["labels"]),
            )
        elapsed = time.perf_counter() - concat_start
        if self.log_timing:
            log.info("[TabICL][concat] elapsed %.1fs", elapsed)
        return split_tables

    def fit(
        self,
        output_dir: str | Path,
        data_path: str | Path | None = None,
        perturbation_key: str = "perturbation",
        context_key: str | list[str] | None = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        n_cells: int | None = None,
        counts_layer: str | None = None,
        max_epochs: int | None = None,
        accelerator: str | None = None,
        devices: str | None = None,
        logger: Any | None = None,
        seed: int = 42,
        save_representations: bool = False,
        datamodule: Any | None = None,
    ) -> dict[str, Any]:
        del data_path, perturbation_key, context_key, train_ratio, val_ratio, test_ratio
        del n_cells, counts_layer, max_epochs, accelerator, devices
        del save_representations
        fit_start = time.perf_counter()
        if not self.modality_pickle_paths:
            raise ValueError(
                "modality_pickle_paths must contain at least one modality."
            )
        if datamodule is None:
            raise ValueError("TabICLMultiviewModel requires an external datamodule.")
        if hasattr(datamodule, "setup"):
            log.info("[TabICL] Running datamodule.setup()...")
            datamodule.setup()

        fold_id = int(getattr(datamodule, "split_id", self.split_id))
        split_json_path_raw = getattr(
            datamodule, "split_json_path", str(self.split_json_path)
        )
        split_json_path = Path(str(split_json_path_raw))
        if not split_json_path.exists():
            raise FileNotFoundError(f"Split JSON not found: {split_json_path}")
        fold_splits = load_split_json(split_json_path=split_json_path, split_id=fold_id)
        fold_splits = {
            k: _normalize_labels(v, self.control_label) for k, v in fold_splits.items()
        }
        _validate_split_disjointness(
            fold_splits=fold_splits,
            strict=self.strict_split_checks,
        )
        log.info(
            "[TabICL] Starting fit: fold=%d, modalities=%d, x_%s=%d, y_%s=%d, cross_decomp=%s, ica_algo=%s, ica_fun=%s, ica_seeds=%d, r2_thresh=%.3f, concat=%s, batch_key=%s, fusion=%s",
            fold_id,
            len(self.modality_pickle_paths),
            self.x_decomposition,
            self.x_pca_n_components,
            self.y_decomposition,
            self.y_pca_n_components,
            self.cross_decomposition,
            self.ica_algorithm,
            self.ica_fun,
            self.ica_n_seeds,
            self.ica_r2_threshold,
            self.concat_modality_features,
            self.batch_key,
            self.fusion_weighting_mode,
        )
        if self.log_device_info:
            cuda_available = torch.cuda.is_available()
            log.info(
                "[TabICL] Device visibility: cuda_available=%s cuda_device_count=%d",
                cuda_available,
                torch.cuda.device_count() if cuda_available else 0,
            )
            if cuda_available:
                device_name = torch.cuda.get_device_name(0)
                log.info("[TabICL] Primary CUDA device: %s", device_name)
            log.info(
                "[TabICL] Note: this class delegates device handling to tabicl internals; GPU usage can be bursty."
            )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        adata = self._prepare_adata_from_datamodule(datamodule=datamodule)
        log.info(
            "[TabICL] Loaded AnnData: n_obs=%d n_vars=%d", adata.n_obs, adata.n_vars
        )
        adata_logfc = _build_rna_logfc_adata(
            adata=adata,
            perturbation_key=self.perturbation_key,
            batch_key=self.batch_key,
            control_label=self.control_label,
        )
        if "mean" not in adata_logfc.layers:
            raise ValueError("Expected 'mean' layer in RNA pseudobulk aggregate.")
        gene_matrix = to_dense_float32(adata_logfc.layers["mean"])
        pert_labels = adata_logfc.obs[self.perturbation_key].astype(str).to_numpy()
        gene_index = {p: i for i, p in enumerate(pert_labels.tolist())}
        gene_names = adata_logfc.var_names.astype(str).tolist()
        log.info(
            "[TabICL] Built RNA logFC table: n_perturbations=%d n_genes=%d",
            gene_matrix.shape[0],
            gene_matrix.shape[1],
        )

        modality_results: dict[str, dict[str, Any]] = {}
        dropped_modalities: dict[str, str] = {}

        if self.concat_modality_features:
            # --- Concatenated per-modality NMF features mode ---
            log.info("[TabICL] Using concatenated modality features mode")
            feature_maps: dict[str, dict[str, np.ndarray]] = {}
            for modality_name, pkl_path in self.modality_pickle_paths.items():
                try:
                    feature_maps[modality_name] = _build_pickle_modality_table(
                        pkl_path=pkl_path,
                        control_label=self.control_label,
                    )
                except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
                    dropped_modalities[modality_name] = str(exc)
                    log.warning("Skipping modality '%s': %s", modality_name, exc)
            if not feature_maps:
                raise ValueError("All modalities failed to load in concat mode.")
            if self.use_coexpression_embedding:
                target_gene_col = (
                    adata_logfc.obs["target_gene"].astype(str).to_numpy()
                    if "target_gene" in adata_logfc.obs.columns
                    else None
                )
                ntc_matrix = (
                    self._extract_ntc_matrix(adata)
                    if self.coexpression_source == "ntc_controls"
                    else None
                )
                feature_maps["gex_coexpression"] = _build_coexpression_feature_map(
                    gene_matrix=gene_matrix,
                    gene_names=gene_names,
                    pert_labels=pert_labels,
                    gene_index=gene_index,
                    fold_splits=fold_splits,
                    control_label=self.control_label,
                    n_components=self.x_pca_n_components,
                    target_gene_col=target_gene_col,
                    ntc_matrix=ntc_matrix,
                )
            concat_tables = self._fit_concatenated(
                feature_maps=feature_maps,
                fold_splits=fold_splits,
                gene_index=gene_index,
                gene_matrix=gene_matrix,
            )
            # Build minimal modality_results and fused for evaluation compatibility
            fused = concat_tables
            modality_weights: dict[str, dict[str, float]] = {}
            stacking_weights: np.ndarray | None = None
            stacking_modality_order: list[str] | None = None
            # Skip to evaluation (no per-modality fusion needed)

        for modality_name, pkl_path in self.modality_pickle_paths.items():
            if self.concat_modality_features:
                continue  # Already handled by _fit_concatenated above
            log.info("[TabICL] Starting modality '%s' from %s", modality_name, pkl_path)
            try:
                feature_map = _build_pickle_modality_table(
                    pkl_path=pkl_path,
                    control_label=self.control_label,
                )
                # Determine ensembling strategy
                n_seeds = (
                    self.ica_n_seeds
                    if self.y_decomposition == "ica" and self.ica_n_seeds > 1
                    else 1
                )
                ensemble_y = (
                    self.ica_ensemble_y_values
                    if self.y_decomposition == "ica"
                    and self.ica_ensemble_y_values is not None
                    and len(self.ica_ensemble_y_values) > 1
                    else None
                )

                if ensemble_y is not None:
                    # Cross-peak ICA ensembling: run at each y_pca value,
                    # average gene-space predictions
                    peak_outs = []
                    for y_val in ensemble_y:
                        log.info(
                            "[TabICL] Cross-peak y=%d (%d/%d) for '%s'",
                            y_val,
                            len(peak_outs) + 1,
                            len(ensemble_y),
                            modality_name,
                        )
                        peak_out = self._fit_single_modality(
                            modality_name=modality_name,
                            feature_map=feature_map,
                            fold_splits=fold_splits,
                            gene_index=gene_index,
                            gene_matrix=gene_matrix,
                            y_pca_override=y_val,
                        )
                        peak_outs.append(peak_out)
                    fit_out = peak_outs[-1]
                    for sn in ("val", "test"):
                        st = fit_out["split_tables"][sn]
                        preds = [
                            po["split_tables"][sn]["predictions"]
                            for po in peak_outs
                        ]
                        varis = [
                            po["split_tables"][sn]["variance_predictions"]
                            for po in peak_outs
                        ]
                        if preds and preds[0].shape[0] > 0:
                            st["predictions"] = np.mean(
                                preds, axis=0
                            ).astype(np.float32)
                            st["mean_predictions"] = st["predictions"]
                            st["variance_predictions"] = np.mean(
                                varis, axis=0
                            ).astype(np.float32)
                    log.info(
                        "[TabICL] Ensembled %d cross-peak y values %s for '%s'",
                        len(ensemble_y),
                        ensemble_y,
                        modality_name,
                    )
                elif n_seeds <= 1:
                    fit_out = self._fit_single_modality(
                        modality_name=modality_name,
                        feature_map=feature_map,
                        fold_splits=fold_splits,
                        gene_index=gene_index,
                        gene_matrix=gene_matrix,
                    )
                else:
                    # Multi-seed ICA ensembling
                    seed_outs = []
                    for seed_idx in range(n_seeds):
                        log.info(
                            "[TabICL] ICA seed %d/%d for '%s'",
                            seed_idx + 1,
                            n_seeds,
                            modality_name,
                        )
                        seed_out = self._fit_single_modality(
                            modality_name=modality_name,
                            feature_map=feature_map,
                            fold_splits=fold_splits,
                            gene_index=gene_index,
                            gene_matrix=gene_matrix,
                            ica_random_state=42 + seed_idx,
                        )
                        seed_outs.append(seed_out)
                    # Average gene-space predictions across seeds
                    fit_out = seed_outs[-1]
                    for sn in ("val", "test"):
                        st = fit_out["split_tables"][sn]
                        preds = [
                            so["split_tables"][sn]["predictions"]
                            for so in seed_outs
                        ]
                        varis = [
                            so["split_tables"][sn]["variance_predictions"]
                            for so in seed_outs
                        ]
                        if preds and preds[0].shape[0] > 0:
                            st["predictions"] = np.mean(
                                preds, axis=0
                            ).astype(np.float32)
                            st["mean_predictions"] = st["predictions"]
                            st["variance_predictions"] = np.mean(
                                varis, axis=0
                            ).astype(np.float32)
                    log.info(
                        "[TabICL] Ensembled %d ICA seeds for '%s'",
                        n_seeds,
                        modality_name,
                    )
                modality_results[modality_name] = {
                    "path": str(pkl_path),
                    "available_perturbations": fit_out["available_perturbations"],
                    "split_counts": fit_out["split_counts"],
                    "x_pca_requested_components": fit_out["x_pca_requested_components"],
                    "x_pca_effective_components": fit_out["x_pca_effective_components"],
                    "x_pca_padding_applied": fit_out["x_pca_padding_applied"],
                    "y_pca_requested_components": fit_out["y_pca_requested_components"],
                    "y_pca_effective_components": fit_out["y_pca_effective_components"],
                    "val": fit_out["split_tables"]["val"],
                    "test": fit_out["split_tables"]["test"],
                    # Decomposition transformers for stacking inverse transform
                    "gene_pca": fit_out["gene_pca"],
                    "gene_scaler": fit_out["gene_scaler"],
                    "y_nmf_shift": fit_out["y_nmf_shift"],
                    "cross_decomp": fit_out["cross_decomp"],
                }
            except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
                dropped_modalities[modality_name] = str(exc)
                log.warning("Skipping modality '%s': %s", modality_name, exc)

        if not self.concat_modality_features:
            if not modality_results:
                raise ValueError(
                    "All configured modalities failed or had empty training overlap; nothing to fit."
                )
            if dropped_modalities:
                log.warning("[TabICL] Dropped modalities: %s", dropped_modalities)
            log.info(
                "[TabICL] Completed modality fitting for %d modalities",
                len(modality_results),
            )

            modality_weights: dict[str, dict[str, float]]
            stacking_weights: np.ndarray | None = None
            stacking_modality_order: list[str] | None = None

        if not self.concat_modality_features and self.fusion_weighting_mode == "none":
            modality_weights = {}
            fused = {
                split_name: _fuse_equal_weight_split(
                    per_modality=modality_results,
                    split_name=split_name,
                    gene_index=gene_index,
                    gene_matrix=gene_matrix,
                    prediction_key="mean_predictions",
                )
                for split_name in ("val", "test")
            }
        elif not self.concat_modality_features and self.fusion_weighting_mode in {"ridge_stacking", "lasso_stacking"}:
            # Learn stacking weights on validation split
            method = (
                "ridge" if self.fusion_weighting_mode == "ridge_stacking" else "lasso"
            )
            stacking_weights, stacking_modality_order = _learn_stacking_weights(
                per_modality=modality_results,
                split_name="val",
                alpha=self.stacking_alpha,
                method=method,
            )

            # Convert to modality_weights dict for logging/saving
            modality_weights = {
                m: {"stacking_weight": float(stacking_weights[i])}
                for i, m in enumerate(stacking_modality_order)
            }

            fused = {
                split_name: _fuse_stacking_split(
                    per_modality=modality_results,
                    split_name=split_name,
                    gene_index=gene_index,
                    gene_matrix=gene_matrix,
                    weights=stacking_weights,
                    modality_order=stacking_modality_order,
                )
                for split_name in ("val", "test")
            }
        elif not self.concat_modality_features:
            # global / variance_modulated modes
            modality_weights = _learn_modality_uncertainty_calibration(
                per_modality=modality_results,
                prediction_key="mean_predictions",
                epsilon=self.uncertainty_weight_epsilon,
            )
            fused = {
                split_name: _fuse_uncertainty_weighted_split(
                    per_modality=modality_results,
                    split_name=split_name,
                    gene_index=gene_index,
                    gene_matrix=gene_matrix,
                    prediction_key="mean_predictions",
                    calibration=modality_weights,
                    epsilon=self.uncertainty_weight_epsilon,
                    weighting_mode=self.fusion_weighting_mode,
                )
                for split_name in ("val", "test")
            }
        log.info(
            "[TabICL] Fused predictions: val=%d test=%d",
            len(fused["val"]["perturbations"]),
            len(fused["test"]["perturbations"]),
        )
        train_split_labels = set(fold_splits["train"])
        _validate_eval_payload(
            split_name="val",
            split_payload=fused["val"],
            fold_split_labels=set(fold_splits["val"]),
            train_labels=train_split_labels,
            strict=self.strict_split_checks,
        )
        _validate_eval_payload(
            split_name="test",
            split_payload=fused["test"],
            fold_split_labels=set(fold_splits["test"]),
            train_labels=train_split_labels,
            strict=self.strict_split_checks,
        )

        dataset_name = str(getattr(datamodule, "dataset", "presage"))
        deg_cache_dir = self.degs_cache_dir or (
            logs_dir / "tabicl_multiview_degs"
        )
        degs = compute_or_load_presage_degs(
            adata=adata,
            perturbation_key=self.perturbation_key,
            control_label=self.control_label,
            cache_dir=deg_cache_dir,
            top_n_genes=2000,
        )
        evaluator, _train_eval_keys, _train_eval_tgts = (
            _build_presage_evaluator(
                adata=adata,
                perturbation_key=self.perturbation_key,
                control_label=self.control_label,
                gene_names=gene_names,
                fold_splits=fold_splits,
                gene_index=gene_index,
                gene_matrix=gene_matrix,
                degs=degs,
                presage_data_root=self.presage_data_root,
                dataset_name=dataset_name,
                seed=seed,
            )
        )
        log.info(
            "[TabICL] Running PRESAGE-style evaluation "
            "on fused val/test predictions..."
        )

        val_raw, val_summary = evaluator.evaluate_split(
            pert_keys=np.asarray(fused["val"]["perturbations"], dtype=object),
            tgts=np.asarray(fused["val"]["true_values"], dtype=np.float32),
            preds=np.asarray(fused["val"]["predictions"], dtype=np.float32),
            test=False,
        )
        test_raw, test_summary = evaluator.evaluate_split(
            pert_keys=np.asarray(fused["test"]["perturbations"], dtype=object),
            tgts=np.asarray(fused["test"]["true_values"], dtype=np.float32),
            preds=np.asarray(fused["test"]["predictions"], dtype=np.float32),
            test=True,
            train_pert_keys=_train_eval_keys,
            train_tgts=_train_eval_tgts,
        )
        log.info("[TabICL] Fused validation summary metrics: %s", val_summary)
        log.info("[TabICL] Fused test summary metrics: %s", test_summary)

        # --- Per-modality PRESAGE evaluation ---
        eval_out_per_modality: dict[
            str, dict[str, dict[str, float | None] | dict[str, float]]
        ] = {}
        for modality_name, modality_result in modality_results.items():
            mod_val = modality_result["val"]
            mod_test = modality_result["test"]
            val_perts = np.asarray(mod_val["perturbations"], dtype=object)
            test_perts = np.asarray(mod_test["perturbations"], dtype=object)
            if val_perts.size == 0 and test_perts.size == 0:
                log.warning(
                    "[TabICL] Skipping per-modality evaluation for '%s': no perturbations",
                    modality_name,
                )
                continue
            try:
                mod_eval: dict[str, dict[str, float | None] | dict[str, float]] = {}
                if val_perts.size > 0:
                    mod_val_raw, mod_val_summary = evaluator.evaluate_split(
                        pert_keys=val_perts,
                        tgts=np.asarray(mod_val["true_values"], dtype=np.float32),
                        preds=np.asarray(mod_val["mean_predictions"], dtype=np.float32),
                        test=False,
                    )
                    mod_eval["val_raw"] = mod_val_raw
                    mod_eval["val_summary"] = mod_val_summary
                else:
                    mod_eval["val_raw"] = {}
                    mod_eval["val_summary"] = {}
                if test_perts.size > 0:
                    mod_test_raw, mod_test_summary = evaluator.evaluate_split(
                        pert_keys=test_perts,
                        tgts=np.asarray(mod_test["true_values"], dtype=np.float32),
                        preds=np.asarray(mod_test["mean_predictions"], dtype=np.float32),
                        test=True,
                        train_pert_keys=_train_eval_keys,
                        train_tgts=_train_eval_tgts,
                    )
                    mod_eval["test_raw"] = mod_test_raw
                    mod_eval["test_summary"] = mod_test_summary
                else:
                    mod_eval["test_raw"] = {}
                    mod_eval["test_summary"] = {}
                eval_out_per_modality[modality_name] = mod_eval
                log.info(
                    "[TabICL] Per-modality '%s' val summary: %s",
                    modality_name,
                    mod_eval["val_summary"],
                )
                log.info(
                    "[TabICL] Per-modality '%s' test summary: %s",
                    modality_name,
                    mod_eval["test_summary"],
                )
            except Exception as exc:
                log.warning(
                    "[TabICL] Per-modality evaluation failed for '%s': %s",
                    modality_name,
                    exc,
                )

        # --- Assemble logger payloads ---
        val_log: dict[str, float] = {}
        val_log.update(
            self._build_metric_log_payload(prefix="val", metrics=val_summary)
        )
        if self.log_raw_eval_metrics:
            val_log.update(
                self._build_metric_log_payload(prefix="val_raw", metrics=val_raw)
            )
        for mod_name, mod_eval in eval_out_per_modality.items():
            mod_key = self._sanitize_metric_key(mod_name)
            val_log.update(
                self._build_metric_log_payload(
                    prefix=f"val_modality_{mod_key}",
                    metrics=mod_eval.get("val_summary", {}),
                )
            )
            if self.log_raw_eval_metrics:
                val_log.update(
                    self._build_metric_log_payload(
                        prefix=f"val_modality_{mod_key}_raw",
                        metrics=mod_eval.get("val_raw", {}),
                    )
                )

        test_log: dict[str, float] = {}
        test_log.update(
            self._build_metric_log_payload(prefix="test", metrics=test_summary)
        )
        if self.log_raw_eval_metrics:
            test_log.update(
                self._build_metric_log_payload(prefix="test_raw", metrics=test_raw)
            )
        for mod_name, mod_eval in eval_out_per_modality.items():
            mod_key = self._sanitize_metric_key(mod_name)
            test_log.update(
                self._build_metric_log_payload(
                    prefix=f"test_modality_{mod_key}",
                    metrics=mod_eval.get("test_summary", {}),
                )
            )
            if self.log_raw_eval_metrics:
                test_log.update(
                    self._build_metric_log_payload(
                        prefix=f"test_modality_{mod_key}_raw",
                        metrics=mod_eval.get("test_raw", {}),
                    )
                )

        weight_log: dict[str, float] = {}
        for modality_name, modality_stats in modality_weights.items():
            metric_key = self._sanitize_metric_key(modality_name)
            # Handle both uncertainty-based (rank_weight) and stacking (stacking_weight)
            weight_val = modality_stats.get("rank_weight") or modality_stats.get(
                "stacking_weight"
            )
            if isinstance(weight_val, (int, float)):
                weight_log[f"weights/{metric_key}"] = float(weight_val)
        if val_log:
            self._log_metrics(logger, val_log, step=0)
        if test_log:
            self._log_metrics(logger, test_log, step=0)
        if weight_log:
            self._log_metrics(logger, weight_log, step=0)

        # --- Write JSON metric files ---
        val_metrics_path = logs_dir / "tabicl_multiview_val_metrics.json"
        test_metrics_path = logs_dir / "tabicl_multiview_test_metrics.json"
        weights_path: Path | None = None
        val_metrics_path.write_text(
            json.dumps(
                _to_json_safe(
                    {
                        "summary": val_summary,
                        "raw": val_raw,
                        "per_modality": {
                            mod_name: {
                                "summary": mod_eval.get("val_summary", {}),
                                "raw": mod_eval.get("val_raw", {}),
                            }
                            for mod_name, mod_eval in eval_out_per_modality.items()
                        },
                    }
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        test_metrics_path.write_text(
            json.dumps(
                _to_json_safe(
                    {
                        "summary": test_summary,
                        "raw": test_raw,
                        "per_modality": {
                            mod_name: {
                                "summary": mod_eval.get("test_summary", {}),
                                "raw": mod_eval.get("test_raw", {}),
                            }
                            for mod_name, mod_eval in eval_out_per_modality.items()
                        },
                    }
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        if self.fusion_weighting_mode != "none":
            weights_path = logs_dir / "tabicl_multiview_modality_weights.json"
            weights_content: dict[str, Any] = {
                "fusion_weighting_mode": self.fusion_weighting_mode,
                "weights": modality_weights,
            }
            if self.fusion_weighting_mode in {"ridge_stacking", "lasso_stacking"}:
                weights_content["stacking_alpha"] = self.stacking_alpha
                if stacking_weights is not None:
                    weights_content["stacking_weights_array"] = (
                        stacking_weights.tolist()
                    )
                if stacking_modality_order is not None:
                    weights_content["stacking_modality_order"] = stacking_modality_order
            else:
                weights_content["uncertainty_weight_epsilon"] = (
                    self.uncertainty_weight_epsilon
                )
            weights_path.write_text(
                json.dumps(_to_json_safe(weights_content), indent=2),
                encoding="utf-8",
            )

        if not self.log_raw_eval_metrics:
            val_raw = {k: float(v) for k, v in val_raw.items()}
            test_raw = {k: float(v) for k, v in test_raw.items()}

        # --- Save pickle artifact ---
        artifact_path = output_dir / "tabicl_multiview_artifact.pkl"
        metadata: dict[str, Any] = {
            "fold_id": fold_id,
            "split_json_path": str(split_json_path),
            "modality_pickle_paths": self.modality_pickle_paths,
            "dropped_modalities": dropped_modalities,
            "fusion_weighting_mode": self.fusion_weighting_mode,
            "x_pca_n_components": int(self.x_pca_n_components),
            "y_pca_n_components": int(self.y_pca_n_components),
            "cross_decomposition": self.cross_decomposition,
            "cross_decomp_max_iter": self.cross_decomp_max_iter,
            "cross_decomp_tol": self.cross_decomp_tol,
            "cross_decomp_scale": self.cross_decomp_scale,
            "ica_algorithm": self.ica_algorithm,
            "ica_fun": self.ica_fun,
            "ica_n_seeds": self.ica_n_seeds,
            "ica_r2_threshold": self.ica_r2_threshold,
            "concat_modality_features": self.concat_modality_features,
            "n_genes": int(gene_matrix.shape[1]),
            "gene_names": gene_names,
            "fused_counts": {
                split: len(fused[split]["perturbations"]) for split in ("val", "test")
            },
        }
        if self.fusion_weighting_mode in {"ridge_stacking", "lasso_stacking"}:
            metadata["stacking_alpha"] = self.stacking_alpha
        else:
            metadata["uncertainty_weight_epsilon"] = self.uncertainty_weight_epsilon
        payload: dict[str, Any] = {
            "metadata": metadata,
            "modalities": modality_results,
            "fused": fused,
            "modality_weights": modality_weights,
            "evaluation": {
                "val": {"summary": val_summary, "raw": val_raw},
                "test": {"summary": test_summary, "raw": test_raw},
            },
            "per_modality_evaluation": {
                mod_name: {
                    "val": {
                        "summary": mod_eval.get("val_summary", {}),
                        "raw": mod_eval.get("val_raw", {}),
                    },
                    "test": {
                        "summary": mod_eval.get("test_summary", {}),
                        "raw": mod_eval.get("test_raw", {}),
                    },
                }
                for mod_name, mod_eval in eval_out_per_modality.items()
            },
        }
        with artifact_path.open("wb") as f:
            pickle.dump(payload, f)
        log.info("[TabICL] Saved artifact to %s", artifact_path)

        self._last_run_payload = {
            "artifact_path": str(artifact_path),
            "val_metrics_path": str(val_metrics_path),
            "test_metrics_path": str(test_metrics_path),
            "weights_path": str(weights_path) if weights_path is not None else None,
            "fusion_weighting_mode": self.fusion_weighting_mode,
            "val_summary": val_summary,
            "test_summary": test_summary,
            "per_modality_val_summary": {
                mod_name: mod_eval.get("val_summary", {})
                for mod_name, mod_eval in eval_out_per_modality.items()
            },
            "per_modality_test_summary": {
                mod_name: mod_eval.get("test_summary", {})
                for mod_name, mod_eval in eval_out_per_modality.items()
            },
        }
        if self.log_timing:
            total_elapsed = time.perf_counter() - fit_start
            log.info("[TabICL] Total fit elapsed %.1fs", total_elapsed)
        return {
            "artifact_path": str(artifact_path),
            "fold_id": fold_id,
            "presage_val_metrics": val_summary,
            "presage_test_metrics": test_summary,
            "presage_val_metrics_file": str(val_metrics_path),
            "presage_test_metrics_file": str(test_metrics_path),
            "tabicl_weights_file": str(weights_path)
            if weights_path is not None
            else None,
            "fusion_weighting_mode": self.fusion_weighting_mode,
            "per_modality_presage_val_metrics": {
                mod_name: mod_eval.get("val_summary", {})
                for mod_name, mod_eval in eval_out_per_modality.items()
            },
            "per_modality_presage_test_metrics": {
                mod_name: mod_eval.get("test_summary", {})
                for mod_name, mod_eval in eval_out_per_modality.items()
            },
        }

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
        del kwargs
        return {"output": x, "embedding": x}

    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        del kwargs
        return x

    def compute_loss(
        self, batch: dict[str, torch.Tensor], training: bool = True
    ) -> dict[str, torch.Tensor]:
        del training
        return {"loss": batch["loss"] if "loss" in batch else torch.tensor(0.0)}

    def save_checkpoint(self, dir_path: str | Path, overwrite: bool = True) -> None:
        dir_path = Path(dir_path)
        if dir_path.exists() and not overwrite:
            raise FileExistsError(f"Checkpoint path exists: {dir_path}")
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "model": "TabICLMultiviewModel",
            "last_run_payload": self._last_run_payload,
        }
        dir_path.write_text(
            json.dumps(_to_json_safe(state), indent=2), encoding="utf-8"
        )

    def load_checkpoint(self, dir_path: str | Path, adata: ad.AnnData) -> None:
        del adata
        dir_path = Path(dir_path)
        if not dir_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {dir_path}")
        payload = json.loads(dir_path.read_text(encoding="utf-8"))
        self._last_run_payload = payload.get("last_run_payload")
