"""Build CD4 GW D1 benchmark using published DESeq2 DE results as targets.

Targets come directly from `GWCD4i.DE_stats.h5ad` (Stim48hr condition).  Each
perturbation row = published `log_fc` + NTC pseudobulk mean, so the model's
internal `per-pert pseudobulk mean - control mean` recovers the DESeq2 log_fc
unchanged.  Control rows hold the actual D1 NTC guide-level log-normalized
pseudobulk, which is also what the TabICL/TabPFN/CatBoost coexpression builder
reads when `coexpression_source=ntc_controls` is set.

Outputs
-------
/hpc/projects/.../presage/data/cd4_gw_d1_destats/
    perturb_processed.h5ad        (n_ntc_guides + n_perts, 10282)
    degs/merged.degs.json         top 2000 DEGs per pert by ascending p_value
/hpc/projects/.../presage/splits/cd4_gw_d1_destats_random_splits/seed_{0..4}.json
"""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

PSEUDOBULK_PATH = Path(
    "/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.pseudobulk_merged.h5ad"
)
DE_STATS_PATH = Path("/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.DE_stats.h5ad")
OUTPUT_BASE = Path("/hpc/projects/icd.fast.ops/multpert/presage/data")
SPLITS_BASE = Path("/hpc/projects/icd.fast.ops/multpert/presage/splits")

DATASET_NAME = "cd4_gw_d1_destats"
DONOR_ID = "CE0008162"  # D1
CONDITION = "Stim48hr"
TOP_N_DEGS = 2000
N_SEEDS = 5
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2


def load_ntc_pseudobulk(var_names: list[str]) -> ad.AnnData:
    """Load D1 Stim48hr non-targeting guide pseudobulk, log-normalized.

    Reindexed to the provided `var_names` (DESeq2 measured genes, 10282).
    """
    print("Loading pseudobulk and filtering to D1/Stim48hr NTC guides...")
    pb = ad.read_h5ad(PSEUDOBULK_PATH)
    mask = (
        (pb.obs["donor_id"] == DONOR_ID)
        & (pb.obs["culture_condition"] == CONDITION)
        & (pb.obs["guide_type"] == "non-targeting")
        & (pb.obs["keep_for_DE"].astype(bool))
    )
    ntc = pb[mask].copy()
    print(f"  NTC guide rows: {ntc.shape}")

    ntc.var_names = ntc.var["gene_name"].astype(str)
    ntc.var_names_make_unique()
    ntc = ntc[:, var_names].copy()

    print("  normalize_total + log1p...")
    sc.pp.normalize_total(ntc, target_sum=1e4)
    sc.pp.log1p(ntc)

    ntc.obs["perturbation"] = "control"
    ntc.obs_names = pd.Index(
        [f"ntc_{g}" for g in ntc.obs["guide_id"].astype(str)], name="obs"
    )
    keep_cols = [c for c in ["guide_id", "perturbation"] if c in ntc.obs.columns]
    ntc.obs = ntc.obs[keep_cols].copy()
    return ntc


def build_perturbation_rows(
    de_stim: ad.AnnData, ntc_mean: np.ndarray, var_names: list[str]
) -> ad.AnnData:
    """One row per perturbation: X = published DESeq2 log_fc + ntc_mean.

    After the model's `pert_mean - ctrl_mean` step this yields `log_fc` exactly.
    NaN entries in `log_fc` are replaced with 0.
    """
    logfc = np.asarray(de_stim.layers["log_fc"], dtype=np.float64)
    logfc = np.nan_to_num(logfc, nan=0.0)

    X = (logfc + ntc_mean.astype(np.float64)).astype(np.float32)
    pert_names = de_stim.obs["target_contrast_gene_name"].astype(str).to_numpy()

    obs = pd.DataFrame(
        {"perturbation": pert_names, "guide_id": pert_names},
        index=pd.Index(pert_names, name="obs"),
    )
    var = pd.DataFrame({"gene_name": var_names}, index=pd.Index(var_names))
    return ad.AnnData(X=X, obs=obs, var=var)


def extract_degs_by_pvalue(
    de_stim: ad.AnnData, var_names: list[str]
) -> dict[str, list[str]]:
    """Top `TOP_N_DEGS` DEGs per perturbation ranked by ascending `p_value`."""
    pval = np.asarray(de_stim.layers["p_value"], dtype=np.float64)
    pval = np.nan_to_num(pval, nan=1.0)

    gene_names = np.asarray(var_names)
    pert_names = de_stim.obs["target_contrast_gene_name"].astype(str).to_numpy()

    degs: dict[str, list[str]] = {}
    for i, pert in enumerate(pert_names):
        order = np.argsort(pval[i])[:TOP_N_DEGS]
        degs[str(pert)] = [str(g) for g in gene_names[order]]
    return degs


def create_splits(pert_names: list[str]) -> dict[int, dict[str, list[str]]]:
    """5 random 60/20/20 train/val/test splits."""
    perts = sorted(pert_names)
    n = len(perts)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    splits: dict[int, dict[str, list[str]]] = {}
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(perts).tolist()
        splits[seed] = {
            "train": [*shuffled[:n_train], "control"],
            "val": shuffled[n_train : n_train + n_val],
            "test": shuffled[n_train + n_val :],
        }
        print(
            f"  seed {seed}: train={len(splits[seed]['train'])} "
            f"val={len(splits[seed]['val'])} test={len(splits[seed]['test'])}"
        )
    return splits


def main() -> None:
    print("Loading DE_stats and filtering to Stim48hr...")
    de = ad.read_h5ad(DE_STATS_PATH)
    de_stim = de[de.obs["culture_condition"] == CONDITION].copy()
    de_stim.var_names = de_stim.var["gene_name"].astype(str)
    de_stim.var_names_make_unique()
    var_names = de_stim.var_names.astype(str).tolist()
    print(f"  DE_stats Stim48hr: {de_stim.shape}")

    ntc = load_ntc_pseudobulk(var_names=var_names)
    ntc_X = ntc.X.toarray() if sparse.issparse(ntc.X) else np.asarray(ntc.X)
    ntc_mean = ntc_X.mean(axis=0).astype(np.float32)
    print(
        f"  NTC pseudobulk: {ntc.shape} "
        f"(mean expr range: [{ntc_mean.min():.3f}, {ntc_mean.max():.3f}])"
    )

    pert_adata = build_perturbation_rows(de_stim, ntc_mean, var_names)
    print(f"  Perturbation rows: {pert_adata.shape}")

    print("Concatenating NTC (control) + perturbation rows...")
    adata = ad.concat([ntc, pert_adata], join="inner")
    adata.obs_names_make_unique()
    print(f"  Final adata: {adata.shape}")
    n_ctrl = (adata.obs["perturbation"] == "control").sum()
    print(f"  control rows: {n_ctrl}, perturbation rows: {adata.n_obs - n_ctrl}")

    out_dir = OUTPUT_BASE / DATASET_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "perturb_processed.h5ad"
    print(f"Writing {out_path}...")
    adata.write_h5ad(out_path)

    print("Extracting DEGs from DE_stats p_value...")
    degs = extract_degs_by_pvalue(de_stim, var_names)
    degs_path = out_dir / "degs" / "merged.degs.json"
    degs_path.parent.mkdir(parents=True, exist_ok=True)
    degs_path.write_text(json.dumps(degs, indent=2), encoding="utf-8")
    print(f"  Saved {len(degs)} DEGs -> {degs_path}")

    print(f"Creating {N_SEEDS} random splits...")
    pert_names = pert_adata.obs["perturbation"].astype(str).unique().tolist()
    splits = create_splits(pert_names)
    splits_dir = SPLITS_BASE / f"{DATASET_NAME}_random_splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for seed, split in splits.items():
        (splits_dir / f"seed_{seed}.json").write_text(
            json.dumps(split), encoding="utf-8"
        )
    print(f"  Splits saved to {splits_dir}")

    print("Done.")


if __name__ == "__main__":
    main()
