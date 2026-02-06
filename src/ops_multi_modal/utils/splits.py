"""Data splitting utilities for train/val/test stratification."""

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
from sklearn.model_selection import train_test_split  # type: ignore[import-untyped]


def _normalize_context_keys(context_key: str | list[str] | None) -> list[str]:
    if context_key is None:
        return []
    if isinstance(context_key, str):
        return [context_key]
    if isinstance(context_key, list):
        if not all(isinstance(item, str) for item in context_key):
            raise ValueError("context_key list must contain only strings")
        return context_key
    raise ValueError("context_key must be a string, list of strings, or None")


def make_stratify_labels(
    adata: ad.AnnData,
    perturbation_key: str,
    context_key: str | list[str] | None = None,
    separator: str = "||",
) -> np.ndarray:
    """Create stratification labels from perturbation and context keys."""
    keys = [perturbation_key, *_normalize_context_keys(context_key)]
    missing = [key for key in keys if key not in adata.obs.columns]
    if missing:
        raise ValueError(f"Missing keys in adata.obs: {missing}")

    if len(keys) == 1:
        return np.asarray(adata.obs[perturbation_key].astype(str).values)

    return np.asarray(adata.obs[keys].astype(str).agg(separator.join, axis=1).values)


def stratified_train_val_test_split(
    adata: ad.AnnData,
    perturbation_key: str,
    context_key: str | list[str] | None = None,
    train_size: float = 0.7,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    split_key: str = "split",
) -> ad.AnnData:
    """Add split column to adata.obs with train/val/test labels.

    Uses stratified splitting to maintain class proportions across splits.

    Parameters
    ----------
    adata : ad.AnnData
        Annotated data matrix.
    perturbation_key : str
        Column in adata.obs for perturbations.
    context_key : str | list[str] | None
        Column(s) in adata.obs used as context for stratification.
    train_size : float, default=0.7
        Proportion of data for training.
    val_size : float, default=0.15
        Proportion of data for validation.
    test_size : float, default=0.15
        Proportion of data for testing.
    seed : int, default=42
        Random seed for reproducibility.
    split_key : str, default="split"
        Name of the column to add to adata.obs.

    Returns
    -------
    ad.AnnData
        AnnData with split column added to obs.

    Raises
    ------
    ValueError
        If stratification keys missing or split proportions don't sum to 1.
    """
    total = train_size + val_size + test_size
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split proportions must sum to 1.0, got {total}")

    labels = make_stratify_labels(
        adata, perturbation_key=perturbation_key, context_key=context_key
    )
    indices = np.arange(len(adata))

    # First split: train vs (val + test)
    val_test_size = val_size + test_size
    train_idx, val_test_idx = train_test_split(
        indices,
        test_size=val_test_size,
        stratify=labels,
        random_state=seed,
    )

    # Second split: val vs test (from the val_test portion)
    val_test_labels = labels[val_test_idx]
    relative_test_size = test_size / val_test_size
    val_idx, test_idx = train_test_split(
        val_test_idx,
        test_size=relative_test_size,
        stratify=val_test_labels,
        random_state=seed,
    )

    # Create split labels
    split_labels = np.empty(len(adata), dtype=object)
    split_labels[train_idx] = "train"
    split_labels[val_idx] = "val"
    split_labels[test_idx] = "test"

    adata.obs[split_key] = split_labels

    return adata
