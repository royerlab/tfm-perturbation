"""Convert Hein 2025 protein location AnnData to a PRESAGE-compatible pickle DataFrame."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import scipy.sparse as sp  # type: ignore[import-untyped]

DEFAULT_INPUT_PATH = (
    "/hpc/websites/public.czbiohub.org/proteinxlocation/datasets/"
    "Hein_2025_HEK293_WT.h5ad"
)
DEFAULT_OUTPUT_PKL = (
    "/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/"
    "proteinxlocation_hein2025_hek293.pkl"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Hein 2025 protein location AnnData (.h5ad) "
            "to a PRESAGE-compatible pickle DataFrame."
        )
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=Path(DEFAULT_INPUT_PATH),
        help="Input .h5ad path.",
    )
    parser.add_argument(
        "--output-pkl",
        type=Path,
        default=Path(DEFAULT_OUTPUT_PKL),
        help="Output .pkl file path for PRESAGE.",
    )
    parser.add_argument(
        "--gene-col",
        type=str,
        default="author_gene_symbol",
        help="Column in adata.obs containing gene symbols.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "float64"],
        default="float64",
        help="Numeric dtype for exported embedding matrix.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    path = args.input_path
    if not path.exists():
        raise FileNotFoundError(f"Input not found: {path}")

    logging.info("Loading: %s", path)
    adata = ad.read_h5ad(str(path))
    logging.info("Raw shape: %s", adata.shape)

    if args.gene_col not in adata.obs:
        raise KeyError(f"Missing column '{args.gene_col}' in adata.obs.")

    X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    index = adata.obs[args.gene_col].astype(str)
    columns = adata.var_names.astype(str).to_numpy()
    df = pd.DataFrame(X, index=index.to_numpy(), columns=columns)

    # Drop rows where gene symbol is NaN (string "nan" after astype)
    nan_mask = df.index == "nan"
    if nan_mask.any():
        logging.info("Dropping %d rows with NaN gene symbols.", nan_mask.sum())
        df = df.loc[~nan_mask]

    # Aggregate duplicates by mean
    n_before = len(df)
    df = df.groupby(df.index).mean()
    n_after = len(df)
    if n_before != n_after:
        logging.info(
            "Aggregated %d duplicate genes: %d -> %d rows.",
            n_before - n_after,
            n_before,
            n_after,
        )

    df = df.astype(np.dtype(args.dtype), copy=False)
    df.sort_index(inplace=True)

    args.output_pkl.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(args.output_pkl)

    logging.info("Saved: %s", args.output_pkl)
    logging.info("Shape: %s", df.shape)
    logging.info("Dtype: %s", df.dtypes.iloc[0])


if __name__ == "__main__":
    main()
