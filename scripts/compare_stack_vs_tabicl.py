"""Compare STACK vs TabICLCellMatch predictions on the full OpenProblems dataset.

1. Load STACK output h5ads and TabICLCellMatch result pickles
2. Compute per-drug pseudobulk logFC for both methods + ground truth
3. Calculate R², Pearson per drug per donor per target cell type
4. Print summary table and save CSV
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.metrics import r2_score

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

CT_COL = "broad_cell_class"
DRUG_COL = "sm_name"
DONOR_COL = "donor_id"
CONTROL_LABEL = "Dimethyl Sulfoxide"


def to_dense(X: np.ndarray | sparse.spmatrix) -> np.ndarray:
    """Convert sparse matrix to dense float32."""
    if sparse.issparse(X):
        return X.toarray().astype(np.float32)
    return np.asarray(X, dtype=np.float32)


def compute_ground_truth_logfc(
    adata: sc.AnnData,
    cell_type: str,
    drugs: list[str],
) -> dict[str, np.ndarray]:
    """Compute pseudobulk logFC vs DMSO control for each drug.

    adata.X is assumed to be log-normalized (normalize_total + log1p).
    logFC = mean(X_drug) - mean(X_ctrl) in this space.
    """
    ct_mask = adata.obs[CT_COL] == cell_type
    ctrl_mask = ct_mask & (adata.obs[DRUG_COL] == CONTROL_LABEL)
    ctrl_pseudo = to_dense(adata[ctrl_mask].X).mean(axis=0)

    logfc = {}
    for drug in drugs:
        drug_mask = ct_mask & (adata.obs[DRUG_COL] == drug)
        n = drug_mask.sum()
        if n == 0:
            continue
        drug_pseudo = to_dense(adata[drug_mask].X).mean(axis=0)
        logfc[drug] = drug_pseudo - ctrl_pseudo
    return logfc


def _lognorm_pseudobulk(X: np.ndarray | sparse.spmatrix) -> np.ndarray:
    """Normalize raw counts per cell (target_sum=1e4), log1p, then mean.

    STACK outputs raw counts.  To compare with ground truth (which lives in
    normalize_total + log1p space), we apply the same transform per cell
    before averaging.
    """
    X = to_dense(X)
    lib_sizes = X.sum(axis=1, keepdims=True)
    lib_sizes = np.where(lib_sizes == 0, 1, lib_sizes)
    normed = X / lib_sizes * 1e4
    return np.log1p(normed).mean(axis=0)


def evaluate_stack_donor(
    stack_dir: Path,
    adata: sc.AnnData,
    target_cts: list[str],
    drugs: list[str],
) -> list[dict]:
    """Evaluate STACK predictions for one donor."""
    rows = []

    # Load STACK control
    ctrl_path = stack_dir / "Dimethyl_Sulfoxide.h5ad"
    if not ctrl_path.exists():
        log.warning("STACK control not found: %s", ctrl_path)
        return rows
    stack_ctrl = sc.read_h5ad(ctrl_path)

    our_genes = adata.var_names.tolist()
    stack_genes = stack_ctrl.var_names.tolist()
    common = [g for g in our_genes if g in stack_genes]
    our_idx = [our_genes.index(g) for g in common]
    stack_idx = [stack_genes.index(g) for g in common]

    for target_ct in target_cts:
        # Ground truth (adata.X is already log-normalized)
        gt_logfc = compute_ground_truth_logfc(adata, target_ct, drugs)

        # STACK control pseudobulk (raw counts → normalize_total + log1p)
        ct_mask = stack_ctrl.obs[CT_COL] == target_ct
        if ct_mask.sum() == 0:
            log.warning("No %r cells in STACK control output", target_ct)
            continue
        stack_ctrl_pseudo = _lognorm_pseudobulk(stack_ctrl[ct_mask].X)

        for drug in drugs:
            if drug not in gt_logfc:
                continue
            safe_drug = drug.replace(" ", "_")
            drug_path = stack_dir / f"{safe_drug}.h5ad"
            if not drug_path.exists():
                continue

            stack_drug = sc.read_h5ad(drug_path)
            ct_mask_drug = stack_drug.obs[CT_COL] == target_ct
            if ct_mask_drug.sum() == 0:
                continue
            stack_drug_pseudo = _lognorm_pseudobulk(stack_drug[ct_mask_drug].X)
            stack_logfc = stack_drug_pseudo[stack_idx] - stack_ctrl_pseudo[stack_idx]

            true_lfc = gt_logfc[drug][our_idx]
            r2 = float(r2_score(true_lfc, stack_logfc))
            pearson = float(np.corrcoef(true_lfc, stack_logfc)[0, 1])

            rows.append(
                {
                    "method": "STACK",
                    "cell_type": target_ct,
                    "drug": drug,
                    "r2": r2,
                    "pearson": pearson,
                    "n_genes": len(common),
                }
            )

    return rows


def evaluate_tabicl_donor(
    results: dict,
    target_cts: list[str],
) -> list[dict]:
    """Evaluate TabICLCellMatch results for one donor."""
    rows = []
    for target_ct in target_cts:
        if target_ct not in results:
            log.warning("TabICL missing target: %r", target_ct)
            continue
        ct_res = results[target_ct]
        for drug, r2 in ct_res["per_drug_r2"].items():
            pearson = ct_res["per_drug_pearson"][drug]
            rows.append(
                {
                    "method": "TabICL-CellMatch",
                    "cell_type": target_ct,
                    "drug": drug,
                    "r2": float(r2),
                    "pearson": float(pearson),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default="/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full",
        help="Directory with per-donor h5ad files",
    )
    parser.add_argument(
        "--results-dir",
        default="/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems",
        help="Root directory with model prediction folders (stack_Donor_1/, tabicl_pca50_Donor_1/, etc.)",
    )
    parser.add_argument(
        "--stack-dir",
        default=None,
        help="STACK output base dir (default: {results-dir}, using stack_{donor}/ naming)",
    )
    parser.add_argument(
        "--tabicl-results",
        nargs="+",
        default=None,
        help="Paths to cellmatch_results.pkl files (one per donor). "
        "If not set, searches {results-dir}/tabicl_pca50_*/cellmatch_results.pkl",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Output CSV path (default: {results-dir}/benchmark_comparison.csv)",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    stack_base = Path(args.stack_dir) if args.stack_dir else results_dir
    output_csv = (
        Path(args.output_csv)
        if args.output_csv
        else results_dir / "benchmark_comparison.csv"
    )

    # Find donor h5ad files
    donor_files = sorted(
        f
        for f in data_dir.glob("*.h5ad")
        if not f.name.endswith(("_context.h5ad", "_test.h5ad"))
        and f.name != "sc_counts.h5ad"
    )
    if not donor_files:
        raise FileNotFoundError(f"No donor h5ad files in {data_dir}")

    log.info("Donor files: %s", [f.name for f in donor_files])

    # Find TabICL results and map to donors
    tabicl_paths = []
    if args.tabicl_results:
        tabicl_paths = [Path(p) for p in args.tabicl_results]
    else:
        tabicl_paths = sorted(results_dir.glob("tabicl_pca50_*/cellmatch_results.pkl"))
        log.info("Found %d TabICL result files", len(tabicl_paths))

    # Map pkl → donor. When --tabicl-results are passed in the same order
    # as donor files (sorted alphabetically), use positional matching.
    donor_names = [f.stem for f in donor_files]
    pkl_to_donor: dict[str, Path] = {}

    if len(tabicl_paths) == len(donor_files):
        for donor_name, pkl_path in zip(donor_names, tabicl_paths):
            pkl_to_donor[donor_name] = pkl_path
            log.info("Mapped %s → %s", donor_name, pkl_path.parent.name)
    elif tabicl_paths:
        log.warning(
            "Got %d pkl files for %d donors — cannot match. "
            "Pass --tabicl-results in same order as donor files (sorted).",
            len(tabicl_paths),
            len(donor_files),
        )

    all_rows: list[dict] = []

    for donor_file in donor_files:
        donor_name = donor_file.stem
        log.info("=" * 60)
        log.info("Donor: %s", donor_name)

        adata = sc.read_h5ad(donor_file)
        drugs = sorted(d for d in adata.obs[DRUG_COL].unique() if d != CONTROL_LABEL)
        # Detect source from context file
        ctx_path = data_dir / f"{donor_name}_context.h5ad"
        if ctx_path.exists():
            ctx_adata = sc.read_h5ad(ctx_path, backed="r")
            source_ct = ctx_adata.obs[CT_COL].iloc[0]
            ctx_adata.file.close()
            target_cts = sorted(
                ct for ct in adata.obs[CT_COL].unique() if ct != source_ct
            )
        else:
            target_cts = sorted(
                ct
                for ct in adata.obs[CT_COL].unique()
                if ct != adata.obs[CT_COL].mode().iloc[0]
            )
        log.info("Target cell types: %s", target_cts)
        log.info("Drugs: %d", len(drugs))

        # --- STACK evaluation ---
        stack_donor_dir = stack_base / f"stack_{donor_name}"
        if stack_donor_dir.exists():
            stack_rows = evaluate_stack_donor(stack_donor_dir, adata, target_cts, drugs)
            for row in stack_rows:
                row["donor"] = donor_name
            all_rows.extend(stack_rows)
            log.info("STACK: %d drug×celltype results", len(stack_rows))
        else:
            log.warning("STACK output not found: %s", stack_donor_dir)

        # --- TabICL evaluation ---
        pkl_path = pkl_to_donor.get(donor_name)
        if pkl_path is not None:
            try:
                with open(pkl_path, "rb") as f:
                    results = pickle.load(f)
                tabicl_rows = evaluate_tabicl_donor(results, target_cts)
                for row in tabicl_rows:
                    row["donor"] = donor_name
                all_rows.extend(tabicl_rows)
                log.info(
                    "TabICL (%s): %d drug×celltype results",
                    pkl_path.parent.name,
                    len(tabicl_rows),
                )
            except Exception as exc:
                log.warning("Failed to load %s: %s", pkl_path, exc)
        else:
            log.warning("No TabICL result matched for %s", donor_name)

    if not all_rows:
        log.warning("No results to compare!")
        return

    # --- Aggregate ---
    df = pd.DataFrame(all_rows)

    log.info("")
    log.info("=" * 80)
    log.info("RESULTS SUMMARY")
    log.info("=" * 80)

    # Per method × cell type summary
    summary = (
        df.groupby(["method", "cell_type", "donor"])
        .agg(
            mean_r2=("r2", "mean"),
            mean_pearson=("pearson", "mean"),
            n_drugs=("drug", "count"),
        )
        .reset_index()
    )
    log.info("\nPer donor × cell type × method:")
    log.info(
        "\n%s",
        summary.to_string(index=False, float_format="%.4f"),
    )

    # Grand summary: method × cell type (averaged over donors)
    grand = (
        df.groupby(["method", "cell_type"])
        .agg(
            mean_r2=("r2", "mean"),
            mean_pearson=("pearson", "mean"),
            n_drugs=("drug", "count"),
        )
        .reset_index()
    )
    log.info("\nGrand summary (averaged over donors):")
    log.info(
        "\n%s",
        grand.to_string(index=False, float_format="%.4f"),
    )

    # Save
    df.to_csv(output_csv, index=False)
    log.info("\nSaved full results to %s", output_csv)

    # Also save summary
    summary_csv = output_csv.parent / "benchmark_summary.csv"
    grand.to_csv(summary_csv, index=False)
    log.info("Saved summary to %s", summary_csv)


if __name__ == "__main__":
    main()
