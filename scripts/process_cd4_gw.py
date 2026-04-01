"""Process CD4 T cell genome-wide perturb-seq data for the benchmark.

Creates benchmark-compatible datasets from the Marson 2025 CD4+ T cell
genome-wide perturb-seq screen (donors D1+D2, all conditions).

Outputs per condition (Rest, Stim8hr, Stim48hr):
  - perturb_processed.h5ad  (pseudobulk aggregated by gene, D1+D2)
  - degs/merged.degs.json   (DEGs per perturbation from DE stats)
  - splits/seed_{0..4}.json (random train/val/test splits)
"""

import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

INPUT_DIR = Path("/hpc/projects/icd.fast.ops/multpert/cd4_gw")
OUTPUT_BASE = Path("/hpc/projects/icd.fast.ops/multpert/presage/data")
SPLITS_BASE = Path("/hpc/projects/icd.fast.ops/multpert/presage/splits")

# Donors D1=CE0008162, D2=CE0006864
DONORS = ["CE0008162", "CE0006864"]
CONDITIONS = ["Rest", "Stim8hr", "Stim48hr"]
DATASET_PREFIX = "cd4_gw"

N_SEEDS = 5
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2
MIN_CELLS_PER_GENE = 10  # minimum cells across guides for a perturbation


def load_pseudobulk():
    """Load pseudobulk, filter to D1+D2 and quality guides."""
    print("Loading pseudobulk...")
    adata = ad.read_h5ad(INPUT_DIR / "GWCD4i.pseudobulk_merged.h5ad")
    print(f"  Raw shape: {adata.shape}")

    # Filter to selected donors
    mask = adata.obs["donor_id"].isin(DONORS)
    adata = adata[mask].copy()
    print(f"  After donor filter (D1+D2): {adata.shape}")

    # Keep only quality-passing guides
    mask = adata.obs["keep_for_DE"].astype(bool)
    adata = adata[mask].copy()
    print(f"  After keep_for_DE filter: {adata.shape}")

    return adata


def aggregate_pseudobulk_by_gene(adata, condition):
    """Aggregate guide-level pseudobulk to gene-level for one condition.

    Sums counts across guides targeting the same gene within each donor,
    then sums across donors to get one pseudobulk per perturbation.
    """
    sub = adata[adata.obs["culture_condition"] == condition].copy()
    print(f"\n  Condition '{condition}': {sub.shape[0]} guide-level samples")

    # Map non-targeting to control
    pert = sub.obs["perturbed_gene_name"].astype(str).copy()
    pert[sub.obs["guide_type"] == "non-targeting"] = "control"
    sub.obs["perturbation"] = pert

    # Aggregate: sum counts per perturbation (across guides and donors)
    groups = sub.obs.groupby("perturbation")
    perts = sorted(groups.groups.keys())

    X_agg = []
    obs_records = []
    for pert in perts:
        idx = groups.groups[pert]
        x = np.asarray(sub[idx].X.sum(axis=0)).flatten()
        n_cells = sub.obs.loc[idx, "n_cells"].sum()
        n_guides = len(idx)
        X_agg.append(x)
        obs_records.append({
            "perturbation": pert,
            "n_cells": n_cells,
            "n_guides": n_guides,
        })

    X_agg = np.vstack(X_agg)
    obs_df = pd.DataFrame(obs_records)
    obs_df.index = obs_df["perturbation"]

    adata_agg = ad.AnnData(
        X=sparse.csr_matrix(X_agg.astype(np.float32)),
        obs=obs_df,
        var=sub.var.copy(),
    )
    adata_agg.var_names = adata_agg.var["gene_name"]
    adata_agg.var_names_make_unique()

    # Filter perturbations with too few cells
    mask = adata_agg.obs["n_cells"] >= MIN_CELLS_PER_GENE
    n_before = adata_agg.shape[0]
    adata_agg = adata_agg[mask].copy()
    print(f"  After gene aggregation: {adata_agg.shape[0]} perturbations "
          f"({n_before - adata_agg.shape[0]} dropped, <{MIN_CELLS_PER_GENE} cells)")

    return adata_agg


def compute_degs(condition, perturbations):
    """Extract DEGs per perturbation from DE stats file.

    Returns dict {perturbation: [gene1, gene2, ...]} sorted by significance.
    """
    print(f"  Computing DEGs for {condition}...")
    de = ad.read_h5ad(INPUT_DIR / "GWCD4i.DE_stats.h5ad")

    # Filter to condition
    de = de[de.obs["culture_condition"] == condition].copy()

    degs = {}
    for pert in perturbations:
        if pert == "control":
            continue
        mask = de.obs["target_contrast_gene_name"] == pert
        if mask.sum() == 0:
            continue

        idx = de.obs.index[mask][0]
        adj_p = de[idx].layers["adj_p_value"].toarray().flatten()
        log_fc = de[idx].layers["log_fc"].toarray().flatten()

        # Rank genes by absolute log fold change (among significant ones)
        gene_names = de.var["gene_name"].values
        # All genes ranked by abs(logFC), most DE first
        order = np.argsort(-np.abs(log_fc))
        degs[pert] = gene_names[order].tolist()

    print(f"  DEGs computed for {len(degs)} perturbations")
    return degs


def create_splits(perturbations, n_seeds=N_SEEDS):
    """Create random train/val/test splits of perturbation names."""
    # Remove control from splits
    perts = [p for p in perturbations if p != "control"]
    n = len(perts)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    splits = {}
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(perts).tolist()
        splits[seed] = {
            "train": shuffled[:n_train] + ["control"],
            "val": shuffled[n_train:n_train + n_val],
            "test": shuffled[n_train + n_val:],
        }
        print(f"  Seed {seed}: train={len(splits[seed]['train'])}, "
              f"val={len(splits[seed]['val'])}, test={len(splits[seed]['test'])}")
    return splits


def process_condition(adata_pb, condition):
    """Process one condition end-to-end."""
    dataset_name = f"{DATASET_PREFIX}_{condition.lower()}"
    print(f"\n{'='*60}")
    print(f"Processing: {dataset_name}")
    print(f"{'='*60}")

    # 1. Aggregate pseudobulk
    adata_agg = aggregate_pseudobulk_by_gene(adata_pb, condition)

    # 2. Save h5ad
    out_dir = OUTPUT_BASE / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    h5ad_path = out_dir / "perturb_processed.h5ad"
    adata_agg.write_h5ad(h5ad_path)
    print(f"  Saved: {h5ad_path} ({adata_agg.shape})")

    # 3. Compute DEGs
    perturbations = adata_agg.obs["perturbation"].tolist()
    degs_dir = out_dir / "degs"
    degs_dir.mkdir(exist_ok=True)
    degs = compute_degs(condition, perturbations)
    with open(degs_dir / "merged.degs.json", "w") as f:
        json.dump(degs, f)
    print(f"  Saved DEGs: {degs_dir / 'merged.degs.json'}")

    # 4. Create splits
    print("  Creating splits...")
    splits = create_splits(perturbations)
    splits_dir = SPLITS_BASE / f"{dataset_name}_random_splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for seed, split in splits.items():
        with open(splits_dir / f"seed_{seed}.json", "w") as f:
            json.dump(split, f)
    print(f"  Saved splits to: {splits_dir}")

    return adata_agg


def main():
    adata_pb = load_pseudobulk()

    for condition in CONDITIONS:
        process_condition(adata_pb, condition)

    print(f"\n{'='*60}")
    print("All conditions processed successfully!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
