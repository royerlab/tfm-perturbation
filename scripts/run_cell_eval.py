#!/usr/bin/env python
"""Run cell-eval metrics on STACK, TabICL-CellMatch, CatBoost-CellMatch predictions.

For each model x donor x cell_type:
  1. Build predicted AnnData from per-drug h5ad files
  2. Build real AnnData from donor h5ad
  3. Align genes, intersect drugs
  4. Run cell-eval MetricsEvaluator
  5. Save per-perturbation + aggregated CSVs

Finally combines all results into a single CSV.

Usage:
    python scripts/run_cell_eval.py --output-dir /path/to/output
    python scripts/run_cell_eval.py --output-dir /path/to/output --profile minimal
    python scripts/run_cell_eval.py --output-dir /path/to/output --models STACK CatBoost-CellMatch
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import polars as pl

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(
    "/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full"
)
OUTPUT_ROOT = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems")

# Naming convention: {model}_{variant}_{donor}/
# STACK:    stack_{donor}/           → contains per-drug h5ad files directly
# TabICL:   tabicl_pca{N}_{donor}/  → contains predictions/ subdir
# CatBoost: catboost_pca{N}_{donor}/ → contains predictions/ subdir
# TabICL gene-level: tabicl_gene_{donor}/ → contains predictions/ subdir
DONORS = ["Donor_1", "Donor_2", "Donor_3"]

MODELS: dict[str, dict[str, Path]] = {
    "STACK": {d: OUTPUT_ROOT / f"stack_{d}" for d in DONORS},
    **{
        f"TabICL-pca{n}": {
            d: OUTPUT_ROOT / f"tabicl_pca{n}_{d}" / "predictions" for d in DONORS
        }
        for n in [10, 20, 50, 100, 200]
    },
    "CatBoost-CellMatch": {
        d: OUTPUT_ROOT / f"catboost_pca50_{d}" / "predictions" for d in DONORS
    },
}

DONOR_DATA: dict[str, Path] = {d: DATA_DIR / f"{d}.h5ad" for d in DONORS}

TARGET_CTS = ["NK cells", "B cells", "Myeloid cells"]
DRUG_COL = "sm_name"
CT_COL = "broad_cell_class"
CONTROL = "Dimethyl Sulfoxide"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _lognorm(X: Any) -> np.ndarray:
    """normalize_total(1e4) + log1p on raw count matrix."""
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=np.float32)
    lib = X.sum(axis=1, keepdims=True)
    lib = np.where(lib == 0, 1, lib)
    return np.log1p(X / lib * 1e4).astype(np.float32)


def _build_stack_filename_map(donor_path: Path) -> dict[str, str]:
    """Build filename_stem → real drug name mapping from donor adata.

    STACK sanitises filenames with ``drug.replace(" ","_").replace("/","_")``.
    Reverse this by building the same mapping from known drug names.
    """
    adata = ad.read_h5ad(donor_path, backed="r")
    drugs = list(adata.obs[DRUG_COL].unique())
    adata.file.close()
    mapping: dict[str, str] = {}
    for drug in drugs:
        safe = str(drug).replace(" ", "_").replace("/", "_")
        mapping[safe] = str(drug)
    return mapping


def build_pred_adata(
    pred_dir: Path,
    cell_type: str,
    model_name: str,
    stack_name_map: dict[str, str] | None = None,
) -> ad.AnnData | None:
    """Load per-drug h5ads, filter to *cell_type*, concatenate."""
    ct_col = CT_COL if model_name == "STACK" else "predicted_cell_type"

    adatas: list[ad.AnnData] = []
    for f in sorted(pred_dir.glob("*.h5ad")):
        a = ad.read_h5ad(f)
        mask = a.obs[ct_col] == cell_type
        if mask.sum() == 0:
            continue
        sub = a[mask].copy()

        if model_name == "STACK":
            # STACK keeps original obs; drug identity comes from filename
            drug_name = (stack_name_map or {}).get(f.stem, f.stem.replace("_", " "))
            sub.obs[DRUG_COL] = drug_name
            # Normalise raw counts to match ground-truth space
            sub.X = _lognorm(sub.X)

        adatas.append(sub)

    if not adatas:
        return None
    combined = ad.concat(adatas)
    # Inverse PCA can produce slightly negative values; clip for cell-eval
    X = (
        combined.X.toarray()
        if hasattr(combined.X, "toarray")
        else np.asarray(combined.X)
    )
    np.clip(X, 0, None, out=X)
    combined.X = X
    return combined


def build_real_adata(
    donor_path: Path,
    cell_type: str,
    drugs: set[str],
) -> ad.AnnData:
    """Subset donor adata to *cell_type* and given drugs + control."""
    adata = ad.read_h5ad(donor_path)
    mask = (adata.obs[CT_COL] == cell_type) & (
        adata.obs[DRUG_COL].isin(drugs | {CONTROL})
    )
    return adata[mask].copy()


def align_and_intersect(
    adata_pred: ad.AnnData,
    adata_real: ad.AnnData,
) -> tuple[ad.AnnData, ad.AnnData]:
    """Align genes and intersect drugs between pred and real."""
    # Gene intersection
    common_genes = sorted(set(adata_pred.var_names) & set(adata_real.var_names))
    adata_pred = adata_pred[:, common_genes].copy()
    adata_real = adata_real[:, common_genes].copy()

    # Drug intersection
    common_drugs = set(adata_pred.obs[DRUG_COL].unique()) & set(
        adata_real.obs[DRUG_COL].unique()
    )
    adata_pred = adata_pred[adata_pred.obs[DRUG_COL].isin(common_drugs)].copy()
    adata_real = adata_real[adata_real.obs[DRUG_COL].isin(common_drugs)].copy()

    return adata_pred, adata_real


# ---------------------------------------------------------------------------
# Single evaluation
# ---------------------------------------------------------------------------
def run_single_eval(
    model: str,
    donor: str,
    cell_type: str,
    output_dir: Path,
    profile: str = "full",
    num_threads: int = -1,
) -> tuple[pl.DataFrame, pl.DataFrame] | None:
    """Run cell-eval for one model x donor x cell_type."""
    from cell_eval import MetricsEvaluator

    pred_dir = MODELS[model][donor]
    donor_path = DONOR_DATA[donor]

    safe_ct = cell_type.replace(" ", "_")
    outdir = output_dir / model / donor / safe_ct
    outdir.mkdir(parents=True, exist_ok=True)

    # Build filename→drug mapping for STACK
    stack_name_map = None
    if model == "STACK":
        stack_name_map = _build_stack_filename_map(donor_path)

    log.info("[%s / %s / %s] Building pred adata ...", model, donor, cell_type)
    adata_pred = build_pred_adata(pred_dir, cell_type, model, stack_name_map)
    if adata_pred is None:
        log.warning("  No predictions found — skipping")
        return None

    pred_drugs = set(adata_pred.obs[DRUG_COL].unique()) - {CONTROL}
    log.info("  pred: %d cells, %d drugs", adata_pred.n_obs, len(pred_drugs))

    adata_real = build_real_adata(donor_path, cell_type, pred_drugs)
    log.info("  real: %d cells", adata_real.n_obs)

    adata_pred, adata_real = align_and_intersect(adata_pred, adata_real)
    n_drugs = len(set(adata_pred.obs[DRUG_COL].unique()) - {CONTROL})
    log.info(
        "  aligned: %d genes, %d drugs, pred=%d cells, real=%d cells",
        adata_pred.n_vars,
        n_drugs,
        adata_pred.n_obs,
        adata_real.n_obs,
    )

    t0 = time.perf_counter()
    evaluator = MetricsEvaluator(
        adata_pred=adata_pred,
        adata_real=adata_real,
        control_pert=CONTROL,
        pert_col=DRUG_COL,
        num_threads=num_threads,
        outdir=str(outdir),
    )
    results, agg_results = evaluator.compute(profile=profile, write_csv=True)
    elapsed = time.perf_counter() - t0
    log.info("  cell-eval done in %.1fs", elapsed)

    # Tag with metadata
    meta_cols = [
        pl.lit(model).alias("model"),
        pl.lit(donor).alias("donor"),
        pl.lit(cell_type).alias("cell_type"),
    ]
    results = results.with_columns(meta_cols)
    agg_results = agg_results.with_columns(meta_cols)

    # Save tagged intermediate results
    results.write_csv(outdir / "per_drug_results.csv")
    agg_results.write_csv(outdir / "agg_results.csv")
    log.info("  saved to %s", outdir)

    return results, agg_results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Run cell-eval benchmark")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root output directory for all results.",
    )
    parser.add_argument(
        "--profile",
        default="full",
        choices=["full", "minimal", "anndata", "de", "vcc", "pds"],
        help="cell-eval metric profile (default: full).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODELS.keys()),
        choices=list(MODELS.keys()),
        help="Models to evaluate (default: all).",
    )
    parser.add_argument(
        "--donors",
        nargs="+",
        default=list(DONOR_DATA.keys()),
        help="Donors to evaluate (default: all).",
    )
    parser.add_argument(
        "--cell-types",
        nargs="+",
        default=TARGET_CTS,
        help="Cell types to evaluate (default: all).",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=-1,
        help="Threads for DE computation (-1 = all).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_per_drug: list[pl.DataFrame] = []
    all_agg: list[pl.DataFrame] = []

    for model in args.models:
        for donor in args.donors:
            if donor not in MODELS[model]:
                log.warning("No predictions for %s / %s — skipping", model, donor)
                continue
            for cell_type in args.cell_types:
                result = run_single_eval(
                    model=model,
                    donor=donor,
                    cell_type=cell_type,
                    output_dir=args.output_dir,
                    profile=args.profile,
                    num_threads=args.num_threads,
                )
                if result is not None:
                    per_drug, agg = result
                    all_per_drug.append(per_drug)
                    all_agg.append(agg)

    # Combine all results
    if all_per_drug:
        combined_per_drug = pl.concat(all_per_drug)
        combined_agg = pl.concat(all_agg)

        combined_per_drug.write_csv(args.output_dir / "all_per_drug_results.csv")
        combined_agg.write_csv(args.output_dir / "all_agg_results.csv")
        log.info(
            "Combined results: %d per-drug rows, %d agg rows → %s",
            len(combined_per_drug),
            len(combined_agg),
            args.output_dir,
        )
    else:
        log.warning("No results produced.")


if __name__ == "__main__":
    main()
