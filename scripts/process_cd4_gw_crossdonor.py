"""Create cross-donor prediction datasets for CD4 GW benchmark.

For each (train_donor, D3) pair:
  - Computes perturbation intersection across D1 ∩ D2 ∩ D3
  - Filters genes to union(top 3k HVG, perturbation intersection genes)
  - Creates per-donor h5ads (train donor + D3) filtered to this gene/pert set
  - Creates intersection-based splits (60/20/20 train/val/test)
  - Computes DEGs per donor

Prerequisite: raw pseudobulk at INPUT_DIR / GWCD4i.pseudobulk_merged.h5ad
"""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

INPUT_DIR = Path("/hpc/projects/icd.fast.ops/multpert/cd4_gw")
OUTPUT_BASE = Path("/hpc/projects/icd.fast.ops/multpert/presage/data")
SPLITS_BASE = Path("/hpc/projects/icd.fast.ops/multpert/presage/splits")

DONORS = {"D1": "CE0008162", "D2": "CE0006864", "D3": "CE0008678"}
TRAIN_DONORS = ["D1", "D2"]
TEST_DONOR = "D3"

N_SEEDS = 5
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
MIN_CELLS_PER_GENE = 10
N_HVG = 3000


def aggregate_by_gene(adata_pb, donor_id, condition):
    """Aggregate guide-level pseudobulk to gene-level for one donor+condition."""
    mask = (adata_pb.obs["donor_id"] == donor_id) & (
        adata_pb.obs["culture_condition"] == condition
    )
    sub = adata_pb[mask].copy()

    pert = sub.obs["perturbed_gene_name"].astype(str).copy()
    pert[sub.obs["guide_type"] == "non-targeting"] = "control"
    sub.obs["perturbation"] = pert

    agg = {}
    for p, idx in sub.obs.groupby("perturbation").groups.items():
        x = np.asarray(sub[idx].X.sum(axis=0)).flatten()
        n_cells = sub.obs.loc[idx, "n_cells"].sum()
        agg[p] = (x, n_cells)
    return agg


def compute_logfc(rest_agg, stim_agg):
    """Compute logFC(Stim48hr / Rest) per perturbation.

    Returns logfc_mat, rest_cpm_mat, stim_cpm_mat, obs_df.
    """
    shared = sorted(
        set(rest_agg.keys())
        & set(stim_agg.keys())
        - {
            p
            for p in rest_agg
            if rest_agg[p][1] < MIN_CELLS_PER_GENE
            or stim_agg.get(p, (None, 0))[1] < MIN_CELLS_PER_GENE
        }
    )

    logfc_mat, rest_cpm_mat, stim_cpm_mat = [], [], []
    obs_records = []

    for pert in shared:
        rest_counts, rest_ncells = rest_agg[pert]
        stim_counts, stim_ncells = stim_agg[pert]

        rest_total = rest_counts.sum()
        stim_total = stim_counts.sum()
        rest_cpm = rest_counts / rest_total * 1e6 if rest_total > 0 else rest_counts
        stim_cpm = stim_counts / stim_total * 1e6 if stim_total > 0 else stim_counts

        lfc = np.log2(stim_cpm + 1) - np.log2(rest_cpm + 1)

        logfc_mat.append(lfc)
        rest_cpm_mat.append(rest_cpm)
        stim_cpm_mat.append(stim_cpm)
        obs_records.append(
            {
                "perturbation": pert,
                "n_cells_rest": rest_ncells,
                "n_cells_stim48hr": stim_ncells,
            }
        )

    obs_df = pd.DataFrame(obs_records)
    obs_df.index = pd.RangeIndex(len(obs_df))
    return (
        np.vstack(logfc_mat).astype(np.float32),
        np.vstack(rest_cpm_mat).astype(np.float32),
        np.vstack(stim_cpm_mat).astype(np.float32),
        obs_df,
    )


def process_donor(adata_pb, donor_label, var_df):
    """Process one donor: compute logFC, return AnnData."""
    donor_id = DONORS[donor_label]
    print(f"  Processing {donor_label} ({donor_id})...")

    rest_agg = aggregate_by_gene(adata_pb, donor_id, "Rest")
    stim_agg = aggregate_by_gene(adata_pb, donor_id, "Stim48hr")
    logfc_mat, rest_cpm, stim_cpm, obs_df = compute_logfc(rest_agg, stim_agg)

    adata = ad.AnnData(
        X=sparse.csr_matrix(logfc_mat),
        obs=obs_df,
        var=var_df.copy(),
        layers={
            "rest_cpm": sparse.csr_matrix(rest_cpm),
            "stim48hr_cpm": sparse.csr_matrix(stim_cpm),
        },
    )
    adata.var_names = adata.var["gene_name"]
    adata.var_names_make_unique()
    print(f"    {adata.shape[0]} perturbations, {adata.shape[1]} genes")
    return adata


def select_gene_set(donor_adatas, pert_intersection, n_hvg=N_HVG):
    """Select genes: union of top N HVG + perturbation intersection genes.

    HVGs are computed as highest-variance genes in logFC across perturbations,
    pooling all donors for a stable estimate.
    """
    # Pool logFC from all donors for HVG computation
    all_X = []
    for adata in donor_adatas.values():
        X = adata.X.toarray() if sparse.issparse(adata.X) else np.array(adata.X)
        all_X.append(X)
    pooled = np.vstack(all_X)
    gene_var = np.var(pooled, axis=0)

    var_names = donor_adatas[next(iter(donor_adatas))].var_names
    hvg_idx = np.argsort(-gene_var)[:n_hvg]
    hvg_genes = set(var_names[hvg_idx])

    # Perturbation genes present in var_names
    pert_genes = pert_intersection & set(var_names)

    gene_set = sorted(hvg_genes | pert_genes)
    print(f"  Top {n_hvg} HVG: {len(hvg_genes)}")
    print(f"  Perturbation genes in var_names: {len(pert_genes)}")
    print(f"  Overlap: {len(hvg_genes & pert_genes)}")
    print(f"  Final gene set (union): {len(gene_set)}")
    return gene_set


def compute_degs(adata):
    """Compute DEGs per perturbation: genes ranked by |logFC|."""
    X = adata.X.toarray() if sparse.issparse(adata.X) else np.array(adata.X)
    var_names = adata.var_names.values
    perts = adata.obs["perturbation"].tolist()

    degs = {}
    for i, pert in enumerate(perts):
        if pert == "control":
            continue
        order = np.argsort(-np.abs(X[i]))
        degs[pert] = var_names[order].tolist()
    return degs


def create_splits(pert_intersection, n_seeds=N_SEEDS):
    """Create random 60/20/20 splits from the perturbation intersection."""
    perts = sorted(p for p in pert_intersection if p != "control")
    n = len(perts)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    splits = {}
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(perts).tolist()
        splits[seed] = {
            "train": [*shuffled[:n_train], "control"],
            "val": shuffled[n_train : n_train + n_val],
            "test": shuffled[n_train + n_val :],
        }
        print(
            f"  Seed {seed}: train={len(splits[seed]['train'])}, "
            f"val={len(splits[seed]['val'])}, test={len(splits[seed]['test'])}"
        )
    return splits


def main():
    # --- Load raw pseudobulk ---
    print("Loading raw pseudobulk...")
    adata_pb = ad.read_h5ad(INPUT_DIR / "GWCD4i.pseudobulk_merged.h5ad")
    mask = adata_pb.obs["donor_id"].isin(DONORS.values()) & adata_pb.obs[
        "keep_for_DE"
    ].astype(bool)
    adata_pb = adata_pb[mask].copy()
    var_df = adata_pb.var.copy()
    print(f"  Filtered pseudobulk: {adata_pb.shape}")

    # --- Process each donor ---
    print("\nProcessing donors...")
    donor_adatas = {}
    for label in DONORS:
        donor_adatas[label] = process_donor(adata_pb, label, var_df)

    # --- Compute perturbation intersection D1 ∩ D2 ∩ D3 ---
    pert_sets = {}
    for label, adata in donor_adatas.items():
        pert_sets[label] = set(adata.obs["perturbation"].unique()) - {"control"}
    pert_intersection = pert_sets["D1"] & pert_sets["D2"] & pert_sets["D3"]
    print(f"\nPerturbation intersection D1∩D2∩D3: {len(pert_intersection)}")
    print(f"  CTRL in intersection: {'CTRL' in pert_intersection}")

    # --- Select gene set: 3k HVG ∪ perturbation genes ---
    print("\nSelecting gene set...")
    gene_set = select_gene_set(donor_adatas, pert_intersection)

    # --- Filter adatas to intersection perturbations + gene set ---
    for label in donor_adatas:
        adata = donor_adatas[label]
        # Keep intersection perturbations + control
        keep_perts = pert_intersection | {"control"}
        mask = adata.obs["perturbation"].isin(keep_perts)
        adata = adata[mask, :][:, gene_set].copy()
        donor_adatas[label] = adata
        print(f"  {label} filtered: {adata.shape}")

    # --- Create splits (shared across all donor pairs) ---
    print("\nCreating splits...")
    splits = create_splits(pert_intersection)

    # --- Save per-donor pair outputs ---
    for train_label in TRAIN_DONORS:
        dataset_name = f"cd4_gw_{train_label.lower()}_pred_d3"
        print(f"\n{'=' * 60}")
        print(f"Saving: {dataset_name}")
        print(f"{'=' * 60}")

        train_adata = donor_adatas[train_label]
        test_adata = donor_adatas[TEST_DONOR]

        # Save train donor h5ad
        out_dir = OUTPUT_BASE / dataset_name
        out_dir.mkdir(parents=True, exist_ok=True)
        train_adata.write_h5ad(out_dir / "perturb_processed.h5ad")
        print(f"  Train h5ad ({train_label}): {train_adata.shape}")

        # Save D3 h5ad (shared but saved per-pair for clarity)
        d3_dir = OUTPUT_BASE / f"{dataset_name}_test"
        d3_dir.mkdir(parents=True, exist_ok=True)
        test_adata.write_h5ad(d3_dir / "perturb_processed.h5ad")
        print(f"  Test h5ad (D3): {test_adata.shape}")

        # Splits
        splits_dir = SPLITS_BASE / f"{dataset_name}_random_splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        for seed, split in splits.items():
            with open(splits_dir / f"seed_{seed}.json", "w") as f:
                json.dump(split, f)
        print(f"  Splits saved: {splits_dir}")

        # DEGs from train donor
        train_degs = compute_degs(train_adata)
        degs_dir = out_dir / "degs"
        degs_dir.mkdir(exist_ok=True)
        with open(degs_dir / "merged.degs.json", "w") as f:
            json.dump(train_degs, f)
        print(f"  Train DEGs: {len(train_degs)} perturbations")

        # DEGs from D3 (for test evaluation)
        test_degs = compute_degs(test_adata)
        test_degs_dir = d3_dir / "degs"
        test_degs_dir.mkdir(exist_ok=True)
        with open(test_degs_dir / "merged.degs.json", "w") as f:
            json.dump(test_degs, f)
        print(f"  Test DEGs (D3): {len(test_degs)} perturbations")

    print(f"\n{'=' * 60}")
    print("Done!")
    print(f"Gene set: {len(gene_set)} = {N_HVG} HVG ∪ perturbation intersection genes")
    print(f"Perturbation intersection: {len(pert_intersection)}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
