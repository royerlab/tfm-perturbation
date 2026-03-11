"""Convert pseudobulked AnnData to a PRESAGE-compatible pickle DataFrame."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import scipy.sparse as sp  # type: ignore[import-untyped]

DEFAULT_OUTPUT_PKL = (
    "/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/"
    "cellxstate_ops_cellprofiler_pseudoguide_mean.pkl"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert pseudobulked AnnData (.h5ad or .zarr) or a parquet "
            "DataFrame to a PRESAGE-compatible pickle DataFrame."
        )
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        required=True,
        help="Input path (.h5ad, .zarr, or .parquet).",
    )
    parser.add_argument(
        "--output-pkl",
        type=Path,
        default=Path(DEFAULT_OUTPUT_PKL),
        help="Output .pkl file path for PRESAGE.",
    )
    parser.add_argument(
        "--perturbation-col",
        type=str,
        default="perturbation",
        help="Column in adata.obs containing perturbation labels.",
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    path = args.input_path
    if not path.exists():
        raise FileNotFoundError(f"Input not found: {path}")

    logging.info("Loading: %s", path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".h5ad":
        adata = ad.read_h5ad(str(path))
    elif path.is_dir() or path.suffix == ".zarr":
        adata = ad.read_zarr(str(path))
    else:
        raise ValueError(
            f"Unsupported format: {path.suffix}. Use .h5ad, .zarr, or .parquet."
        )

    if path.suffix != ".parquet":
        if args.perturbation_col not in adata.obs:
            raise KeyError(f"Missing column '{args.perturbation_col}' in adata.obs.")
        X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
        index = adata.obs[args.perturbation_col].astype(str).to_numpy()
        columns = adata.var_names.astype(str).to_numpy()
        df = pd.DataFrame(X, index=index, columns=columns)

    out_dtype = np.dtype(args.dtype)
    df = df.astype(out_dtype, copy=False)
    if not df.index.is_unique:
        raise ValueError("Index is not unique; check perturbation column.")
    df.sort_index(inplace=True)

    args.output_pkl.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(args.output_pkl)

    logging.info("Saved: %s", args.output_pkl)
    logging.info("Shape: %s", df.shape)
    logging.info("Dtype: %s", df.dtypes.iloc[0])


if __name__ == "__main__":
    main()
