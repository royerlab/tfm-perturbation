"""Process CD4 GW guide-level pseudobulk for the benchmark.

Creates perturb_processed.h5ad at guide level (multiple rows per gene) from
the precomputed pseudobulk. Each row is one guide's summed counts, normalized
with normalize_total + log1p. This format:
  - Matches the benchmark format (log-normalized expression in .X)
  - Allows models to aggregate guides → genes internally
  - Enables bootstrap resampling across guides per perturbation

Also extracts DEGs from precomputed DE_stats (DESeq2, Stim48hr).

Usage:
    python scripts/process_cd4_gw_singlecell.py
    python scripts/process_cd4_gw_singlecell.py --donor D1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc

from ops_multi_modal.utils.preprocessing import to_dense_float32

PSEUDOBULK_PATH = Path(
    "/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.pseudobulk_merged.h5ad"
)
OUTPUT_BASE = Path("/hpc/projects/icd.fast.ops/multpert/presage/data")
DE_STATS_PATH = Path(
    "/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.DE_stats.h5ad"
)

# D1=CE0008162, D2=CE0006864
DONORS = {"D1": ("CE0008162", "cd4_gw_d1"), "D2": ("CE0006864", "cd4_gw_d2")}
CONDITION = "Stim48hr"
TOP_N_DEGS = 2000


def extract_degs(perturbations: list[str], dataset_name: str) -> None:
    """Extract DEGs from precomputed DE_stats for Stim48hr perturbations."""
    print("  Extracting DEGs from DE_stats...")
    de = ad.read_h5ad(DE_STATS_PATH)
    de = de[de.obs["culture_condition"] == CONDITION].copy()

    gene_names = de.var["gene_name"].values
    logfc = de.layers["log_fc"]
    if hasattr(logfc, "toarray"):
        logfc = logfc.toarray()
    logfc = np.asarray(logfc, dtype=np.float64)

    pert_names = de.obs["target_contrast_gene_name"].astype(str).values
    de_pert_set = set(pert_names)

    degs: dict[str, list[str]] = {}
    for pert in perturbations:
        if pert == "control" or pert not in de_pert_set:
            continue
        idx = np.where(pert_names == pert)[0]
        if len(idx) == 0:
            continue
        row = np.nan_to_num(logfc[idx[0]], nan=0.0)
        order = np.argsort(-np.abs(row))[:TOP_N_DEGS]
        degs[pert] = [str(g) for g in gene_names[order]]

    out_dir = OUTPUT_BASE / dataset_name / "degs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "merged.degs.json"
    out_path.write_text(json.dumps(degs, indent=2), encoding="utf-8")
    print(
        f"  Saved DEGs for {len(degs)}/{len(perturbations) - 1} perturbations"
    )


def process_donor(
    adata_pb: ad.AnnData, donor_label: str, donor_id: str, dataset_name: str
) -> None:
    """Process one donor: filter guides, normalize, save."""
    print(f"\n{'=' * 60}")
    print(f"Processing: {dataset_name} (donor {donor_id}, {CONDITION})")
    print(f"{'=' * 60}")

    # Filter to donor + Stim48hr + quality guides
    mask = (
        (adata_pb.obs["donor_id"] == donor_id)
        & (adata_pb.obs["culture_condition"] == CONDITION)
        & (adata_pb.obs["keep_for_DE"].astype(bool))
    )
    adata = adata_pb[mask].copy()
    print(f"  Filtered: {adata.shape} guides")

    # Create perturbation column
    pert = adata.obs["perturbed_gene_name"].astype(str).copy()
    pert[adata.obs["guide_type"] == "non-targeting"] = "control"
    adata.obs["perturbation"] = pert.values
    n_perts = adata.obs["perturbation"].nunique()
    n_ctrl = (adata.obs["perturbation"] == "control").sum()
    print(f"  Unique perturbations: {n_perts}, control guides: {n_ctrl}")

    # Set var_names to gene symbols (perturbation names are gene symbols)
    adata.var_names = adata.var["gene_name"]
    adata.var_names_make_unique()

    # Normalize guide-level pseudobulk (raw summed counts → log-normalized)
    print("  Normalizing (normalize_total + log1p)...")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Filter to top 5000 highly variable genes
    sc.pp.highly_variable_genes(adata, n_top_genes=5000)
    adata = adata[:, adata.var["highly_variable"]].copy()

    X = to_dense_float32(adata.X[:10])
    print(f"  X range (sample): [{X.min():.3f}, {X.max():.3f}]")

    # Save
    out_dir = OUTPUT_BASE / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "perturb_processed.h5ad"
    print(f"  Saving to {out_path}...")
    adata.write_h5ad(out_path)
    print(f"  Saved: {out_path} ({adata.shape})")

    # Extract DEGs
    perturbations = adata.obs["perturbation"].unique().tolist()
    extract_degs(perturbations, dataset_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--donor",
        choices=["D1", "D2"],
        default=None,
        help="Process single donor (default: both)",
    )
    args = parser.parse_args()

    print("Loading pseudobulk...")
    adata_pb = ad.read_h5ad(PSEUDOBULK_PATH)
    print(f"  Shape: {adata_pb.shape}")

    donors = (
        {args.donor: DONORS[args.donor]} if args.donor else DONORS
    )
    for donor_label, (donor_id, dataset_name) in donors.items():
        process_donor(adata_pb, donor_label, donor_id, dataset_name)

    print(f"\n{'=' * 60}")
    print("Done!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
