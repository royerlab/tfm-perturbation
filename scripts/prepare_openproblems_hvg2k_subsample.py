"""Create subsampled h5ad files for the context cell count sweep (2k HVG).

For each donor x fraction:
  - TabICL/CatBoost/TabPFN: subsample source control cells (T cells + DMSO)
    in {Donor}_hvg2k.h5ad, keep all other cells intact.
  - STACK: subsample all cells in {Donor}_hvg2k_context.h5ad.

Output files (written to --data-dir):
  {Donor}_hvg2k_sub{frac}.h5ad          — subsampled log-normalized (TabICL/CatBoost/TabPFN)
  {Donor}_hvg2k_context_sub{frac}.h5ad  — subsampled raw counts (STACK context)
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
CONTROL_LABEL = "Dimethyl Sulfoxide"
SOURCE_CT = "T cells"

FRACTIONS = [0.1, 0.25, 0.5, 0.75]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default="/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    rng = np.random.default_rng(args.seed)

    # Auto-detect donors from *_hvg2k.h5ad files
    hvg_files = sorted(
        f
        for f in data_dir.glob("*_hvg2k.h5ad")
        if "_hvg2k_context" not in f.name and "_hvg2k_test" not in f.name
    )
    if not hvg_files:
        log.error("No *_hvg2k.h5ad files found in %s", data_dir)
        return

    donors = [f.stem.replace("_hvg2k", "") for f in hvg_files]
    log.info("Donors: %s", donors)
    log.info("Fractions: %s", FRACTIONS)

    for donor, hvg_file in zip(donors, hvg_files):
        # --- TabICL / CatBoost / TabPFN subsampling ---
        log.info("Loading %s ...", hvg_file.name)
        adata = sc.read_h5ad(hvg_file)

        source_ctrl_mask = (adata.obs[CT_COL] == SOURCE_CT) & (
            adata.obs[DRUG_COL] == CONTROL_LABEL
        )
        n_source_ctrl = int(source_ctrl_mask.sum())
        source_ctrl_idx = np.where(source_ctrl_mask.values)[0]
        other_idx = np.where(~source_ctrl_mask.values)[0]

        for frac in FRACTIONS:
            n_keep = max(1, int(frac * n_source_ctrl))
            sampled = rng.choice(source_ctrl_idx, size=n_keep, replace=False)
            keep_idx = np.sort(np.concatenate([sampled, other_idx]))
            sub = adata[keep_idx].copy()

            out_path = data_dir / f"{donor}_hvg2k_sub{frac}.h5ad"
            log.info(
                "  %s: %s (source ctrl: %d/%d)",
                out_path.name,
                sub.shape,
                n_keep,
                n_source_ctrl,
            )
            sub.write_h5ad(out_path)

        # --- STACK context subsampling ---
        ctx_file = data_dir / f"{donor}_hvg2k_context.h5ad"
        if not ctx_file.exists():
            log.warning("  %s not found, skipping STACK context", ctx_file.name)
            continue

        log.info("Loading %s ...", ctx_file.name)
        ctx_adata = sc.read_h5ad(ctx_file)
        n_total = ctx_adata.n_obs

        for frac in FRACTIONS:
            n_keep = max(1, int(frac * n_total))
            sampled = np.sort(rng.choice(n_total, size=n_keep, replace=False))
            sub = ctx_adata[sampled].copy()

            out_path = data_dir / f"{donor}_hvg2k_context_sub{frac}.h5ad"
            log.info("  %s: %s (%d/%d)", out_path.name, sub.shape, n_keep, n_total)
            sub.write_h5ad(out_path)

    log.info("Done.")


if __name__ == "__main__":
    main()
