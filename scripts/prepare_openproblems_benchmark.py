"""Prepare per-donor h5ad files for TabICLCellMatch and STACK benchmarks.

1. Load the full OpenProblems sc_counts.h5ad
2. Print summary (shape, donors, drugs, cell types, obs columns)
3. Standardize column names to match our conventions
4. Write per-donor h5ad files for TabICLCellMatch (log-normalized .X)
5. Write STACK context/test h5ad files per donor (raw counts in .X)

Output file conventions
-----------------------
The source h5ad has log-normalized expression in ``.X`` and raw integer
counts in ``.raw.X``.  Different models expect different inputs, so we
write two families of files:

* ``{Donor}.h5ad`` — **log-normalized** ``.X``.
  Consumed exclusively by TabICL-CellMatch and CatBoost-CellMatch
  (via ``model.data_file_path``).  These models operate on log-normalized
  expression directly.

* ``{Donor}_context.h5ad`` / ``{Donor}_test.h5ad`` — **raw counts** in ``.X``.
  Consumed exclusively by STACK, which expects unnormalized integer counts
  as input and also outputs raw counts.  Evaluation scripts
  (``run_cell_eval.py``) apply ``normalize_total(1e4) + log1p`` to STACK
  predictions before comparing against the log-normalized ground truth
  from ``{Donor}.h5ad``.

The benchmark scripts enforce this split: TabICL/CatBoost scripts
explicitly skip ``*_context.h5ad`` and ``*_test.h5ad`` files, and STACK
scripts only glob ``*_context.h5ad``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import scanpy as sc

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# Our convention columns (from tutorial data)
CT_COL = "broad_cell_class"
DRUG_COL = "sm_name"
DONOR_COL = "donor_id"
CONTROL_LABEL = "Dimethyl Sulfoxide"

# Known column mappings: full dataset → our convention
COLUMN_MAP = {
    "cell_type": CT_COL,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full/sc_counts.h5ad",
        help="Path to downloaded sc_counts.h5ad",
    )
    parser.add_argument(
        "--output-dir",
        default="/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full",
        help="Output directory for per-donor files",
    )
    parser.add_argument(
        "--source-cell-type",
        default=None,
        help="Source cell type label (auto-detected if not set)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load ---
    log.info("Loading %s ...", args.input)
    adata = sc.read_h5ad(args.input)
    log.info("Shape: %s", adata.shape)
    log.info("obs columns: %s", list(adata.obs.columns))

    # --- Standardize column names ---
    for src, dst in COLUMN_MAP.items():
        if src in adata.obs.columns and dst not in adata.obs.columns:
            log.info("Mapping column %r → %r", src, dst)
            adata.obs[dst] = adata.obs[src]

    # Verify required columns exist
    for col in [CT_COL, DRUG_COL, DONOR_COL]:
        if col not in adata.obs.columns:
            # Try common alternatives
            alternatives = {
                CT_COL: ["cell_type", "celltype", "CellType"],
                DRUG_COL: ["sm_name", "drug", "compound", "perturbation"],
                DONOR_COL: ["donor_id", "donor", "batch", "sample"],
            }
            found = False
            for alt in alternatives.get(col, []):
                if alt in adata.obs.columns:
                    log.info("Mapping column %r → %r", alt, col)
                    adata.obs[col] = adata.obs[alt]
                    found = True
                    break
            if not found:
                raise KeyError(
                    f"Required column {col!r} not found. "
                    f"Available: {list(adata.obs.columns)}"
                )

    # --- Summary ---
    donors = sorted(adata.obs[DONOR_COL].unique())
    drugs = sorted(adata.obs[DRUG_COL].unique())
    cell_types = sorted(adata.obs[CT_COL].unique())
    n_drugs_no_ctrl = len([d for d in drugs if d != CONTROL_LABEL])

    log.info("Donors (%d): %s", len(donors), donors)
    log.info("Drugs (%d excl. control): %s", n_drugs_no_ctrl, drugs[:10])
    if len(drugs) > 10:
        log.info("  ... and %d more", len(drugs) - 10)
    log.info("Cell types (%d): %s", len(cell_types), cell_types)

    # Detect source cell type
    source_ct = args.source_cell_type
    if source_ct is None:
        # Pick the T cell type (most common label containing "t cell" or "T cell")
        t_candidates = [
            ct for ct in cell_types if "t cell" in ct.lower() or ct.lower() == "t cells"
        ]
        if len(t_candidates) == 1:
            source_ct = t_candidates[0]
        elif len(t_candidates) > 1:
            # Pick the one with most cells
            counts = {ct: (adata.obs[CT_COL] == ct).sum() for ct in t_candidates}
            source_ct = max(counts, key=counts.get)
        else:
            raise ValueError(
                f"Cannot auto-detect source cell type. Cell types: {cell_types}. "
                "Use --source-cell-type to specify."
            )
    log.info("Source cell type: %r", source_ct)

    target_cts = [ct for ct in cell_types if ct != source_ct]
    log.info("Target cell types: %s", target_cts)

    # --- Check for raw counts (needed by STACK) ---
    has_raw = adata.raw is not None
    if has_raw:
        log.info("Found .raw — will use raw counts for STACK context/test files")
    else:
        log.warning(
            "No .raw found — STACK context/test files will use .X "
            "(STACK expects raw counts!)"
        )

    # --- Write per-donor files ---
    for donor in donors:
        donor_mask = adata.obs[DONOR_COL] == donor
        donor_adata = adata[donor_mask].copy()
        safe_donor = str(donor).replace(" ", "_")

        # Full per-donor h5ad (for TabICLCellMatch — log-normalized .X)
        donor_path = output_dir / f"{safe_donor}.h5ad"
        log.info(
            "Writing %s: %s (%d drugs, %d cell types) [log-normalized]",
            donor_path.name,
            donor_adata.shape,
            donor_adata.obs[DRUG_COL].nunique(),
            donor_adata.obs[CT_COL].nunique(),
        )
        donor_adata.write_h5ad(donor_path)

        # STACK context: source cell type, all conditions (drugs + DMSO)
        # STACK expects raw counts in .X
        ctx_mask = donor_adata.obs[CT_COL] == source_ct
        ctx_adata = donor_adata[ctx_mask].copy()
        if has_raw:
            raw_idx = np.where(donor_mask.values)[0][ctx_mask.values]
            ctx_adata.X = adata.raw.X[raw_idx]
        ctx_path = output_dir / f"{safe_donor}_context.h5ad"
        log.info(
            "  context (%s): %s (%d conditions) [raw counts]",
            source_ct,
            ctx_adata.shape,
            ctx_adata.obs[DRUG_COL].nunique(),
        )
        ctx_adata.write_h5ad(ctx_path)

        # STACK test: target cell types, DMSO only
        # STACK expects raw counts in .X
        test_mask = (donor_adata.obs[CT_COL] != source_ct) & (
            donor_adata.obs[DRUG_COL] == CONTROL_LABEL
        )
        test_adata = donor_adata[test_mask].copy()
        if has_raw:
            raw_idx = np.where(donor_mask.values)[0][test_mask.values]
            test_adata.X = adata.raw.X[raw_idx]
        test_path = output_dir / f"{safe_donor}_test.h5ad"
        log.info(
            "  test (target ctrl): %s (%s) [raw counts]",
            test_adata.shape,
            sorted(test_adata.obs[CT_COL].unique()),
        )
        test_adata.write_h5ad(test_path)

    # --- Print config snippet for TabICL ---
    log.info("")
    log.info("=" * 60)
    log.info("Config values for TabICL benchmark:")
    log.info("  source_cell_type: %r", source_ct)
    log.info("  target_cell_types: %s", target_cts)
    log.info("  cell_type_col: %r", CT_COL)
    log.info("  drug_col: %r", DRUG_COL)
    log.info("  control_label: %r", CONTROL_LABEL)
    log.info("  donor files: %s", [f"{d}.h5ad" for d in donors])
    log.info("=" * 60)


if __name__ == "__main__":
    main()
