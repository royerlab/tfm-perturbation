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
