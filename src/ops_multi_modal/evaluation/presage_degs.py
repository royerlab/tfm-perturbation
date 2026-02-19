"""DEG preparation utilities for PRESAGE-compatible evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad  # type: ignore[import-untyped]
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
