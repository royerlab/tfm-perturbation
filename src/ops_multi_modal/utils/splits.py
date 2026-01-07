"""Data splitting utilities for train/val/test stratification."""

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
from sklearn.model_selection import train_test_split  # type: ignore[import-untyped]


def stratified_train_val_test_split(
    adata: ad.AnnData,
    target_key: str,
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
    target_key : str
        Column in adata.obs to stratify by.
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
        If target_key not in adata.obs or split proportions don't sum to 1.
    """
    if target_key not in adata.obs.columns:
        raise ValueError(f"target_key '{target_key}' not found in adata.obs")

    total = train_size + val_size + test_size
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split proportions must sum to 1.0, got {total}")

    labels = adata.obs[target_key].values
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
