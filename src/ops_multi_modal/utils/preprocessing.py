"""Shared preprocessing helpers for transcriptomics models."""

from __future__ import annotations

from typing import Any

import numpy as np


def filter_min_samples(
    adata: Any,
    labels: np.ndarray,
    min_samples: int,
) -> Any:
    """Filter AnnData rows with fewer than min_samples per label."""
    if min_samples <= 1:
        return adata
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    valid_labels = unique_labels[label_counts >= min_samples]
    keep_mask = np.isin(labels, valid_labels)
    return adata[keep_mask].copy()


def maybe_subsample(
    adata: Any,
    n_cells: int | None,
    seed: int,
) -> Any:
    """Subsample AnnData rows when n_cells is specified."""
    if n_cells is None or n_cells >= len(adata):
        return adata
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(adata), size=n_cells, replace=False)
    return adata[idx].copy()


def sanitize_perturbation_label(label: str) -> str:
    """Sanitize perturbation labels to PRESAGE-compatible tokens."""
    return label.replace("+", "_").replace("ctrl", "").strip("_") or "control"


def normalize_perturbation_label(label: str, control_label: str) -> str:
    """Normalize perturbation labels and map known control aliases."""
    raw = str(label).strip()
    compact = raw.replace("-", "").replace("_", "").replace(" ", "").lower()
    # NOTE: "ctrl" excluded — collides with the real gene CTRL (serine protease)
    control_aliases = {"ntc", "control", "nontargeting", "non targeting"}
    if compact in control_aliases:
        return str(control_label)
    return sanitize_perturbation_label(raw)


def to_dense_float32(
    x: Any,
    ensure_2d: bool = False,
) -> np.ndarray:
    """Convert sparse/dense matrix-like input to float32 ndarray."""
    if hasattr(x, "toarray"):
        arr = np.asarray(x.toarray(), dtype=np.float32)
    else:
        arr = np.asarray(x, dtype=np.float32)

    if not ensure_2d:
        return arr
    if arr.ndim == 2:
        return arr.astype(np.float32, copy=False)
    if arr.ndim == 3 and arr.shape[1] == 1:
        return arr[:, 0, :].astype(np.float32, copy=False)
    if arr.ndim == 1:
        return arr.reshape(1, -1).astype(np.float32, copy=False)
    if arr.ndim > 2:
        return arr.reshape(arr.shape[0], -1).astype(np.float32, copy=False)
    raise ValueError(f"Unexpected matrix shape for 2D conversion: {arr.shape}")
