"""Precompute and persist pseudobulk DEGs for perturb_multimodal."""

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

from tfm_perturbation.evaluation.presage_degs import (  # type: ignore[import-untyped]  # noqa: E402
    compute_or_load_presage_degs_pseudobulk,
)
from tfm_perturbation.utils import (  # noqa: E402
    normalize_perturbation_label,  # type: ignore[import-untyped]
)

DEFAULT_RNA_ZARR = (
    "/hpc/projects/icd.fast.ops/multpert/perturb_multimodal/processed/"
    "perturb_multi_rna_filtered.zarr"
)
DEFAULT_DEGS_DIR = (
    "/hpc/projects/icd.fast.ops/multpert/perturb_multimodal/processed/degs"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Precompute pseudobulk PRESAGE-compatible DEGs and write "
            "merged.degs.json to a persistent cache directory."
        )
    )
    parser.add_argument(
        "--rna-zarr-path",
        type=Path,
        default=Path(DEFAULT_RNA_ZARR),
        help="perturb_multimodal RNA AnnData zarr path.",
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
        default="target_gene",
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
        default="control",
        help="Control perturbation label.",
    )
    parser.add_argument(
        "--top-n-genes",
        type=int,
        default=2000,
        help="Top genes to keep per perturbation.",
    )
    parser.add_argument(
        "--feature-type-col",
        type=str,
        default="feature_types",
        help="Optional adata.var column used to keep only expression features.",
    )
    parser.add_argument(
        "--feature-type-value",
        type=str,
        default="Gene Expression",
        help="Value in --feature-type-col identifying expression features.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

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

    adata.obs[args.output_perturbation_key] = (
        adata.obs[args.input_perturbation_col]
        .astype(str)
        .map(
            lambda x: normalize_perturbation_label(x, control_label=args.control_label)
        )
    )

    logging.info("Computing/loading pseudobulk DEGs in %s", args.degs_dir)
    degs = compute_or_load_presage_degs_pseudobulk(
        adata=adata,
        perturbation_key=args.output_perturbation_key,
        control_label=args.control_label,
        cache_dir=args.degs_dir,
        top_n_genes=int(args.top_n_genes),
        feature_type_col=args.feature_type_col,
        feature_type_value=args.feature_type_value,
    )

    merged_path = Path(args.degs_dir) / "merged.degs.json"
    logging.info("Done. merged file: %s", merged_path)
    logging.info("Perturbations with DEGs: %s", len(degs))


if __name__ == "__main__":
    main()
