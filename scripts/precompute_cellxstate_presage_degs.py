"""Precompute and persist PRESAGE-style DEGs for CellxState."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import anndata as ad  # type: ignore[import-untyped]

# Allow running this script directly from repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ops_multi_modal.evaluation.presage_degs import (  # type: ignore[import-untyped]
    compute_or_load_presage_degs,
)
from ops_multi_modal.utils import (
    normalize_perturbation_label,  # type: ignore[import-untyped]
)

DEFAULT_RNA_ZARR = "/hpc/projects/icd.fast.ops/multpert/cellxstate/adata_cropseq.zarr"
DEFAULT_DEGS_DIR = "/hpc/projects/icd.fast.ops/multpert/cellxstate/degs"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Precompute PRESAGE-compatible DEGs and write merged.degs.json to a "
            "persistent cache directory."
        )
    )
    parser.add_argument(
        "--rna-zarr-path",
        type=Path,
        default=Path(DEFAULT_RNA_ZARR),
        help="CellxState RNA AnnData zarr path.",
    )
    parser.add_argument(
        "--degs-dir",
        type=Path,
        default=Path(DEFAULT_DEGS_DIR),
        help="Directory where DEG json files will be stored.",
    )
    parser.add_argument(
        "--input-perturbation-col",
        type=str,
        default="perturbation",
        help="Source perturbation column in adata.obs.",
    )
    parser.add_argument(
        "--output-perturbation-key",
        type=str,
        default="Perturbation",
        help="Normalized perturbation key used for DEG computation/output.",
    )
    parser.add_argument(
        "--control-label",
        type=str,
        default="NTC",
        help="Control perturbation label.",
    )
    parser.add_argument(
        "--top-n-genes",
        type=int,
        default=2000,
        help="Top genes to keep from rank_genes_groups per perturbation.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    if not args.rna_zarr_path.exists():
        raise FileNotFoundError(f"RNA zarr not found: {args.rna_zarr_path}")

    logging.info("Loading RNA zarr: %s", args.rna_zarr_path)
    adata = ad.read_zarr(str(args.rna_zarr_path))

    if args.input_perturbation_col not in adata.obs:
        available = ", ".join(map(str, adata.obs.columns.tolist()))
        raise KeyError(
            f"Missing perturbation column '{args.input_perturbation_col}'. "
            f"Available columns: {available}"
        )

    adata.obs[args.output_perturbation_key] = adata.obs[args.input_perturbation_col].astype(
        str
    ).map(lambda x: normalize_perturbation_label(x, control_label=args.control_label))

    logging.info("Computing/loading DEGs in %s", args.degs_dir)
    degs = compute_or_load_presage_degs(
        adata=adata,
        perturbation_key=args.output_perturbation_key,
        control_label=args.control_label,
        cache_dir=args.degs_dir,
        top_n_genes=int(args.top_n_genes),
    )

    merged_path = Path(args.degs_dir) / "merged.degs.json"
    logging.info("Done. merged file: %s", merged_path)
    logging.info("Perturbations with DEGs: %s", len(degs))


if __name__ == "__main__":
    main()
