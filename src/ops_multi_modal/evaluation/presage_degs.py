"""DEG preparation utilities for PRESAGE-compatible evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import scanpy as sc  # type: ignore[import-untyped]


def compute_or_load_presage_degs(
    adata: ad.AnnData,
    perturbation_key: str,
    control_label: str,
    cache_dir: str | Path,
    top_n_genes: int = 2000,
) -> dict[str, list[str]]:
    """Compute and cache DEG ranking per perturbation for PRESAGE evaluator."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    merged_path = cache_path / "merged.degs.json"
    legacy_merged_path = cache_path / "merged_degs.json"
    if merged_path.exists():
        return json.loads(merged_path.read_text(encoding="utf-8"))
    if legacy_merged_path.exists():
        return json.loads(legacy_merged_path.read_text(encoding="utf-8"))

    if perturbation_key not in adata.obs:
        raise KeyError(
            f"Missing perturbation key '{perturbation_key}' for DEG computation."
        )

    adata_work = adata.copy()
    adata_work.obs[perturbation_key] = adata_work.obs[perturbation_key].astype(str)
    if control_label not in set(adata_work.obs[perturbation_key].tolist()):
        raise ValueError(
            f"Control label '{control_label}' missing for DEG computation "
            f"with key '{perturbation_key}'."
        )

    adata_work.obs[perturbation_key] = adata_work.obs[perturbation_key].astype(
        "category"
    )
    n_genes = min(int(top_n_genes), int(adata_work.n_vars))
    if adata_work.X.max() > 1000:
        sc.pp.normalize_total(adata_work, inplace=True)
        sc.pp.log1p(adata_work)
    sc.tl.rank_genes_groups(
        adata_work,
        groupby=perturbation_key,
        reference=control_label,
        method="wilcoxon",
        rankby_abs=True,
        n_genes=n_genes,
    )

    rank_key = "rank_genes_groups"
    names_matrix = adata_work.uns[rank_key]["names"]
    groups = [
        g for g in adata_work.obs[perturbation_key].cat.categories if g != control_label
    ]
    degs: dict[str, list[str]] = {}
    for group in groups:
        genes = [str(g) for g in names_matrix[group].tolist() if str(g)]
        if genes:
            degs[str(group)] = genes
            group_path = cache_path / f"{group}.json"
            group_path.write_text(json.dumps(genes, indent=2), encoding="utf-8")

    merged_path.write_text(json.dumps(degs, indent=2), encoding="utf-8")
    return degs


def compute_or_load_presage_degs_pseudobulk(
    adata: ad.AnnData,
    perturbation_key: str,
    control_label: str,
    cache_dir: str | Path,
    top_n_genes: int = 2000,
    feature_type_col: str | None = None,
    feature_type_value: str | None = None,
) -> dict[str, list[str]]:
    """Compute and cache perturbation DEGs using pseudobulk profiles.

    This aggregates counts by perturbation (sum), performs library-size
    normalization + log1p, and ranks genes by absolute log-expression shift
    against the control pseudobulk profile.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    merged_path = cache_path / "merged.degs.json"
    legacy_merged_path = cache_path / "merged_degs.json"
    if merged_path.exists():
        return json.loads(merged_path.read_text(encoding="utf-8"))
    if legacy_merged_path.exists():
        return json.loads(legacy_merged_path.read_text(encoding="utf-8"))

    if perturbation_key not in adata.obs:
        raise KeyError(
            f"Missing perturbation key '{perturbation_key}' for DEG computation."
        )

    labels = adata.obs[perturbation_key].astype(str).to_numpy()
    if control_label not in set(labels.tolist()):
        raise ValueError(
            f"Control label '{control_label}' missing for DEG computation "
            f"with key '{perturbation_key}'."
        )

    unique_labels = list(dict.fromkeys(labels.tolist()))
    adata_work = adata
    if feature_type_col and feature_type_value:
        if feature_type_col not in adata.var:
            raise KeyError(
                f"Missing feature type column '{feature_type_col}' in adata.var."
            )
        feature_mask = (
            adata.var[feature_type_col].astype(str) == str(feature_type_value)
        ).to_numpy()
        if not np.any(feature_mask):
            raise ValueError(
                f"No features match {feature_type_col}={feature_type_value!r}."
            )
        adata_work = adata[:, feature_mask].copy()

    n_genes_total = int(adata_work.n_vars)
    n_genes_keep = min(int(top_n_genes), n_genes_total)
    var_names = np.asarray(adata_work.var_names.astype(str))

    pseudobulk: dict[str, np.ndarray] = {}
    for label in unique_labels:
        mask = labels == label
        if not np.any(mask):
            continue
        summed = np.asarray(adata_work.X[mask].sum(axis=0)).ravel().astype(np.float64)
        lib_size = float(summed.sum())
        if lib_size > 0.0:
            summed = (summed / lib_size) * 1e4
        summed = np.log1p(summed)
        pseudobulk[str(label)] = summed

    if control_label not in pseudobulk:
        raise ValueError(
            f"Control label '{control_label}' missing after pseudobulk aggregation."
        )

    control_profile = pseudobulk[control_label]
    degs: dict[str, list[str]] = {}
    for label, profile in pseudobulk.items():
        if label == control_label:
            continue
        effect = profile - control_profile
        order = np.argsort(-np.abs(effect))
        top_idx = order[:n_genes_keep]
        genes = [str(g) for g in var_names[top_idx].tolist() if str(g)]
        if genes:
            degs[label] = genes
            group_path = cache_path / f"{label}.json"
            group_path.write_text(json.dumps(genes, indent=2), encoding="utf-8")

    merged_path.write_text(json.dumps(degs, indent=2), encoding="utf-8")
    return degs
