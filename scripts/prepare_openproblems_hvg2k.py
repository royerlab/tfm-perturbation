"""Prepare 2k-HVG-filtered per-donor h5ad files (top 2000 highly variable genes).

Same as prepare_openproblems_hvg.py but with 2000 genes and ``_hvg2k`` suffix,
matching the evaluation protocol in the STACK paper.

Output files:
  {Donor}_hvg2k.h5ad          — log-normalized, 2k HVGs (TabICL/CatBoost)
  {Donor}_hvg2k_context.h5ad  — raw counts, 2k HVGs (STACK context)
  {Donor}_hvg2k_test.h5ad     — raw counts, 2k HVGs (STACK test)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import scanpy as sc

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

CT_COL = "broad_cell_class"
DRUG_COL = "sm_name"
DONOR_COL = "donor_id"
CONTROL_LABEL = "Dimethyl Sulfoxide"

COLUMN_MAP = {"cell_type": CT_COL}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full/sc_counts.h5ad",
    )
    parser.add_argument(
        "--output-dir",
        default="/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full",
    )
    parser.add_argument("--n-top-genes", type=int, default=2000)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading %s ...", args.input)
    adata = sc.read_h5ad(args.input)
    log.info("Full shape: %s", adata.shape)

    for src, dst in COLUMN_MAP.items():
        if src in adata.obs.columns and dst not in adata.obs.columns:
            adata.obs[dst] = adata.obs[src]

    log.info("Computing top %d HVGs on raw counts ...", args.n_top_genes)
    adata_raw = sc.AnnData(X=adata.raw.X, var=adata.raw.var, obs=adata.obs)
    sc.pp.highly_variable_genes(
        adata_raw, n_top_genes=args.n_top_genes, flavor="seurat_v3"
    )
    hvg_mask = adata_raw.var["highly_variable"].reindex(
        adata.var_names, fill_value=False
    )
    hvg_genes = adata.var_names[hvg_mask]
    log.info("Selected %d HVGs", len(hvg_genes))

    cell_types = sorted(adata.obs[CT_COL].unique())
    t_candidates = [ct for ct in cell_types if "t cell" in ct.lower()]
    source_ct = (
        t_candidates[0]
        if len(t_candidates) == 1
        else max(t_candidates, key=lambda ct: (adata.obs[CT_COL] == ct).sum())
    )
    log.info("Source cell type: %r", source_ct)

    has_raw = adata.raw is not None

    donors = sorted(adata.obs[DONOR_COL].unique())
    for donor in donors:
        donor_mask = adata.obs[DONOR_COL] == donor
        donor_adata = adata[donor_mask, hvg_mask].copy()
        safe_donor = str(donor).replace(" ", "_")

        path = output_dir / f"{safe_donor}_hvg2k.h5ad"
        log.info(
            "Writing %s: %s [log-normalized, 2k HVG]", path.name, donor_adata.shape
        )
        donor_adata.write_h5ad(path)

        ctx_mask = donor_adata.obs[CT_COL] == source_ct
        ctx_adata = donor_adata[ctx_mask].copy()
        if has_raw:
            raw_idx = np.where(donor_mask.values)[0][ctx_mask.values]
            raw_var = adata.raw.var_names
            hvg_in_raw = [g for g in hvg_genes if g in raw_var]
            raw_col_idx = [list(raw_var).index(g) for g in hvg_in_raw]
            ctx_adata.X = adata.raw.X[raw_idx][:, raw_col_idx]
        ctx_path = output_dir / f"{safe_donor}_hvg2k_context.h5ad"
        log.info("  context: %s [raw counts, 2k HVG]", ctx_adata.shape)
        ctx_adata.write_h5ad(ctx_path)

        test_mask = (donor_adata.obs[CT_COL] != source_ct) & (
            donor_adata.obs[DRUG_COL] == CONTROL_LABEL
        )
        test_adata = donor_adata[test_mask].copy()
        if has_raw:
            raw_idx = np.where(donor_mask.values)[0][test_mask.values]
            test_adata.X = adata.raw.X[raw_idx][:, raw_col_idx]
        test_path = output_dir / f"{safe_donor}_hvg2k_test.h5ad"
        log.info("  test: %s [raw counts, 2k HVG]", test_adata.shape)
        test_adata.write_h5ad(test_path)

    log.info("Done. 2k HVG files written to %s", output_dir)


if __name__ == "__main__":
    main()
