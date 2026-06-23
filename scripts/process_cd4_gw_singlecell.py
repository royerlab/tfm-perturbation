"""Process CD4 GW guide-level pseudobulk for the benchmark.

Pipeline (per donor, Stim48hr only):
  1. Pick the set of "real" perturbations from GWCD4i.DE_stats.h5ad: those with
     ``ontarget_significant=True`` in the Stim48hr slice. This drops the long
     tail of perturbations whose target gene was not effectively knocked down.
  2. Filter the guide-level pseudobulk to {that perturbation set} + non-targeting
     guides (merged as ``control``), donor match, Stim48hr, keep_for_DE=True.
  3. ``normalize_total(1e4) + log1p`` on the filtered counts.
  4. Select the gene panel as the union of:
        - top 3,000 HVGs (scanpy, default flavor) on the filtered pseudobulk, and
        - the target genes of the retained perturbations (intersected with
          ``var_names`` so we only include genes actually measured).
  5. Write ``perturb_processed.h5ad`` + ``degs/merged.degs.json`` (top-2,000
     DEGs per perturbation by descending ``|log_fc|`` on the final gene panel).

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

from tfm_perturbation.utils.preprocessing import to_dense_float32

PSEUDOBULK_PATH = Path(
    "/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.pseudobulk_merged.h5ad"
)
OUTPUT_BASE = Path("/hpc/projects/icd.fast.ops/multpert/presage/data")
DE_STATS_PATH = Path("/hpc/projects/icd.fast.ops/multpert/cd4_gw/GWCD4i.DE_stats.h5ad")

# D1=CE0008162, D2=CE0006864
DONORS = {"D1": ("CE0008162", "cd4_gw_d1"), "D2": ("CE0006864", "cd4_gw_d2")}
CONDITION = "Stim48hr"
N_HVG = 3000
TOP_N_DEGS = 2000


def load_significant_perturbations() -> tuple[list[str], ad.AnnData]:
    """Return (sorted list of significant target-gene names, Stim48hr DE table).

    Uses ``obs["ontarget_significant"]`` on the Stim48hr slice of DE_stats.
    """
    print("Loading DE_stats and filtering to Stim48hr...")
    de = ad.read_h5ad(DE_STATS_PATH)
    de_stim = de[de.obs["culture_condition"] == CONDITION].copy()
    de_stim.var_names = de_stim.var["gene_name"].astype(str)
    de_stim.var_names_make_unique()

    sig_mask = de_stim.obs["ontarget_significant"].astype(bool)
    sig_targets = (
        de_stim.obs.loc[sig_mask, "target_contrast_gene_name"]
        .astype(str)
        .unique()
        .tolist()
    )
    sig_targets = sorted(set(sig_targets))
    print(
        f"  Stim48hr DE_stats: {de_stim.n_obs} perturbations, "
        f"{len(sig_targets)} with ontarget_significant=True"
    )
    return sig_targets, de_stim


def extract_degs(
    perturbations: list[str],
    de_stim: ad.AnnData,
    gene_panel: list[str],
    dataset_name: str,
) -> None:
    """Top-N DEGs per perturbation by descending |log_fc|, restricted to
    ``gene_panel`` (the final adata gene set).
    """
    print("  Extracting DEGs from DE_stats...")
    gene_panel_set = set(gene_panel)
    gene_names_all = np.asarray(de_stim.var_names.astype(str))
    keep_mask = np.array([g in gene_panel_set for g in gene_names_all])
    gene_names = gene_names_all[keep_mask]

    logfc = de_stim.layers["log_fc"]
    if hasattr(logfc, "toarray"):
        logfc = logfc.toarray()
    logfc = np.asarray(logfc, dtype=np.float64)[:, keep_mask]

    pert_names = de_stim.obs["target_contrast_gene_name"].astype(str).values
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
    print(f"  Saved DEGs for {len(degs)}/{len(perturbations) - 1} perturbations")


def process_donor(
    adata_pb: ad.AnnData,
    donor_label: str,
    donor_id: str,
    dataset_name: str,
    sig_targets: list[str],
    de_stim: ad.AnnData,
) -> None:
    """Process one donor: filter guides, pool by perturbation, normalize, save.

    Pooling strategy: after filtering to significant perturbations + NTCs, sum
    the raw guide counts by perturbation label → one row per perturbation
    (including one ``control`` row pooled from all NTC guides). Then normalize
    and log1p. This yields a tighter per-perturbation target than averaging
    log1p across only ~2 guide pseudobulks.
    """
    print(f"\n{'=' * 60}")
    print(f"Processing: {dataset_name} (donor {donor_id}, {CONDITION})")
    print(f"{'=' * 60}")

    # 1. Filter to donor + Stim48hr + quality guides
    base_mask = (
        (adata_pb.obs["donor_id"] == donor_id)
        & (adata_pb.obs["culture_condition"] == CONDITION)
        & (adata_pb.obs["keep_for_DE"].astype(bool))
    )
    adata = adata_pb[base_mask].copy()
    print(f"  After donor/condition/keep_for_DE filter: {adata.shape} guides")

    # 2. Build perturbation column; subset to significant perts + NTC
    pert = adata.obs["perturbed_gene_name"].astype(str).copy()
    is_ntc = adata.obs["guide_type"] == "non-targeting"
    pert[is_ntc] = "control"
    adata.obs["perturbation"] = pert.values

    sig_set = set(sig_targets)
    keep_pert_mask = np.array(
        [
            (p == "control") or (p in sig_set)
            for p in adata.obs["perturbation"].astype(str)
        ]
    )
    adata = adata[keep_pert_mask].copy()
    n_ctrl_guides = (adata.obs["perturbation"] == "control").sum()
    n_sig = adata.obs["perturbation"].nunique() - (1 if n_ctrl_guides > 0 else 0)
    print(
        f"  After perturbation filter (ontarget_significant + control): "
        f"{adata.shape} guides, {n_sig} significant perts, "
        f"{n_ctrl_guides} control guides"
    )

    # 3. Set var_names = gene symbols
    adata.var_names = adata.var["gene_name"].astype(str)
    adata.var_names_make_unique()

    # 4. POOL by perturbation BEFORE normalization: one row per perturbation
    #    (includes one 'control' row pooling all NTC guides). Sum raw counts.
    print(
        f"  Pooling raw counts by perturbation (n_ntc_guides={n_ctrl_guides} → 1 control row)..."
    )
    pooled = sc.get.aggregate(adata, by=["perturbation"], func="sum")
    pooled.X = pooled.layers["sum"]
    print(f"  Pooled: {pooled.shape}")

    # 5. normalize_total + log1p on per-perturbation pooled counts
    print("  Normalizing (normalize_total + log1p) on pooled counts...")
    sc.pp.normalize_total(pooled, target_sum=1e4)
    sc.pp.log1p(pooled)

    # 6. Gene panel: union(top-3k HVG on pooled adata, target genes ∩ var_names)
    sc.pp.highly_variable_genes(pooled, n_top_genes=N_HVG)
    hvg_mask = pooled.var["highly_variable"].values
    hvg_genes = pooled.var_names[hvg_mask].astype(str).tolist()

    var_set = set(pooled.var_names.astype(str))
    target_genes_in_panel = sorted(set(sig_targets) & var_set)
    panel = sorted(set(hvg_genes) | set(target_genes_in_panel))
    print(
        f"  Gene panel: |HVG|={len(hvg_genes)}, "
        f"|target ∩ var_names|={len(target_genes_in_panel)}, "
        f"|union|={len(panel)}"
    )
    pooled = pooled[:, panel].copy()

    X = to_dense_float32(pooled.X[:10])
    print(
        f"  X range (sample): [{X.min():.3f}, {X.max():.3f}]  final shape: {pooled.shape}"
    )

    # 7. Save h5ad + DEGs restricted to final panel
    out_dir = OUTPUT_BASE / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "perturb_processed.h5ad"
    print(f"  Saving to {out_path}...")
    pooled.write_h5ad(out_path)
    print(f"  Saved: {out_path} ({pooled.shape})")

    perturbations = pooled.obs["perturbation"].unique().tolist()
    extract_degs(perturbations, de_stim, panel, dataset_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--donor",
        choices=["D1", "D2"],
        default=None,
        help="Process single donor (default: both)",
    )
    args = parser.parse_args()

    sig_targets, de_stim = load_significant_perturbations()

    print("\nLoading pseudobulk...")
    adata_pb = ad.read_h5ad(PSEUDOBULK_PATH)
    print(f"  Shape: {adata_pb.shape}")

    donors = {args.donor: DONORS[args.donor]} if args.donor else DONORS
    for donor_label, (donor_id, dataset_name) in donors.items():
        process_donor(
            adata_pb, donor_label, donor_id, dataset_name, sig_targets, de_stim
        )

    print(f"\n{'=' * 60}")
    print("Done!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
