"""Process CD4 T cell genome-wide perturb-seq data for the benchmark.

Creates 2 benchmark-compatible datasets (one per donor, D1 and D2) from the
Marson 2025 CD4+ T cell genome-wide perturb-seq screen.

The logFC ground truth is computed as Stim48hr vs Rest for each perturbation.
Each dataset contains:
  - perturb_processed.h5ad  (pseudobulk per perturbation, both conditions)
  - degs/merged.degs.json   (genes ranked by |logFC| per perturbation)
  - splits/seed_{0..4}.json (random train/val/test splits)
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

# D1=CE0008162, D2=CE0006864, D3=CE0008678
DONORS = {"D1": "CE0008162", "D2": "CE0006864", "D3": "CE0008678"}
DATASET_PREFIX = "cd4_gw"

N_SEEDS = 5
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
MIN_CELLS_PER_GENE = 10


def load_pseudobulk():
    """Load pseudobulk, filter to D1+D2 and quality guides."""
    print("Loading pseudobulk...")
    adata = ad.read_h5ad(INPUT_DIR / "GWCD4i.pseudobulk_merged.h5ad")
    print(f"  Raw shape: {adata.shape}")

    mask = adata.obs["donor_id"].isin(DONORS.values())
    adata = adata[mask].copy()
    print(f"  After donor filter (D1+D2): {adata.shape}")

    mask = adata.obs["keep_for_DE"].astype(bool)
    adata = adata[mask].copy()
    print(f"  After keep_for_DE filter: {adata.shape}")

    return adata


def aggregate_by_gene(adata, donor_id, condition):
    """Aggregate guide-level pseudobulk to gene-level for one donor+condition.

    Returns dict {perturbation: (sum_counts_array, n_cells)}.
    """
    mask = (adata.obs["donor_id"] == donor_id) & (
        adata.obs["culture_condition"] == condition
    )
    sub = adata[mask].copy()

    pert = sub.obs["perturbed_gene_name"].astype(str).copy()
    pert[sub.obs["guide_type"] == "non-targeting"] = "control"
    sub.obs["perturbation"] = pert

    agg = {}
    for p, idx in sub.obs.groupby("perturbation").groups.items():
        x = np.asarray(sub[idx].X.sum(axis=0)).flatten()
        n_cells = sub.obs.loc[idx, "n_cells"].sum()
        agg[p] = (x, n_cells)
    return agg


def compute_logfc(rest_agg, stim_agg, n_genes):
    """Compute logFC(Stim48hr / Rest) per perturbation.

    Uses size-factor-normalized pseudobulk counts:
      logFC = log2((stim / stim_total * 1e6) + 1) - log2((rest / rest_total * 1e6) + 1)

    Returns AnnData with logFC in .X, and .layers['rest_cpm'], .layers['stim48hr_cpm'].
    """
    # Perturbations present in both conditions with enough cells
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

    logfc_mat = []
    rest_cpm_mat = []
    stim_cpm_mat = []
    obs_records = []

    for pert in shared:
        rest_counts, rest_ncells = rest_agg[pert]
        stim_counts, stim_ncells = stim_agg[pert]

        # CPM normalization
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

    logfc_mat = np.vstack(logfc_mat).astype(np.float32)
    rest_cpm_mat = np.vstack(rest_cpm_mat).astype(np.float32)
    stim_cpm_mat = np.vstack(stim_cpm_mat).astype(np.float32)

    obs_df = pd.DataFrame(obs_records)
    obs_df.index = obs_df["perturbation"]

    return logfc_mat, rest_cpm_mat, stim_cpm_mat, obs_df


def compute_degs(logfc_mat, var_names, perturbations):
    """Compute DEGs per perturbation: genes ranked by |logFC|."""
    degs = {}
    for i, pert in enumerate(perturbations):
        if pert == "control":
            continue
        lfc = logfc_mat[i]
        order = np.argsort(-np.abs(lfc))
        degs[pert] = var_names[order].tolist()
    return degs


def create_splits(perturbations, n_seeds=N_SEEDS):
    """Create random train/val/test splits."""
    perts = [p for p in perturbations if p != "control"]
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


def process_donor(adata_pb, donor_label, donor_id, var_df):
    """Process one donor: compute logFC(Stim48hr vs Rest), save all outputs."""
    dataset_name = f"{DATASET_PREFIX}_{donor_label.lower()}"
    print(f"\n{'=' * 60}")
    print(f"Processing: {dataset_name} (donor {donor_id})")
    print(f"{'=' * 60}")

    # Aggregate pseudobulk per perturbation for each condition
    print("  Aggregating Rest...")
    rest_agg = aggregate_by_gene(adata_pb, donor_id, "Rest")
    print(f"    {len(rest_agg)} perturbations")

    print("  Aggregating Stim48hr...")
    stim_agg = aggregate_by_gene(adata_pb, donor_id, "Stim48hr")
    print(f"    {len(stim_agg)} perturbations")

    # Compute logFC
    print("  Computing logFC(Stim48hr vs Rest)...")
    logfc_mat, rest_cpm, stim_cpm, obs_df = compute_logfc(
        rest_agg, stim_agg, adata_pb.shape[1]
    )
    print(
        f"    {obs_df.shape[0]} shared perturbations with >={MIN_CELLS_PER_GENE} cells"
    )

    # Build AnnData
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

    # Save h5ad
    out_dir = OUTPUT_BASE / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    h5ad_path = out_dir / "perturb_processed.h5ad"
    adata.write_h5ad(h5ad_path)
    print(f"  Saved: {h5ad_path} ({adata.shape})")

    # Compute DEGs
    perturbations = obs_df["perturbation"].tolist()
    gene_names = adata.var_names.values
    degs = compute_degs(logfc_mat, gene_names, perturbations)
    degs_dir = out_dir / "degs"
    degs_dir.mkdir(exist_ok=True)
    with open(degs_dir / "merged.degs.json", "w") as f:
        json.dump(degs, f)
    print(f"  Saved DEGs for {len(degs)} perturbations")

    # Create splits
    print("  Creating splits...")
    splits = create_splits(perturbations)
    splits_dir = SPLITS_BASE / f"{dataset_name}_random_splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for seed, split in splits.items():
        with open(splits_dir / f"seed_{seed}.json", "w") as f:
            json.dump(split, f)
    print(f"  Saved splits to: {splits_dir}")

    return adata


def main():
    adata_pb = load_pseudobulk()
    var_df = adata_pb.var.copy()

    for donor_label, donor_id in DONORS.items():
        process_donor(adata_pb, donor_label, donor_id, var_df)

    print(f"\n{'=' * 60}")
    print("Done! Created 3 datasets: cd4_gw_d1, cd4_gw_d2, cd4_gw_d3")
    print("logFC = log2(Stim48hr_CPM + 1) - log2(Rest_CPM + 1)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
