"""Generate PRESAGE-compatible imaging embeddings from CellxState zarr."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import scipy.sparse as sp  # type: ignore[import-untyped]


DEFAULT_IMAGING_ZARR = (
    "/hpc/projects/icd.fast.ops/multpert/cellxstate/adata_ops_cellprofiler_pseudoguide.zarr"
)
DEFAULT_OUTPUT_PKL = (
    "/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/"
    "cellxstate_ops_cellprofiler_pseudoguide_mean.pkl"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate CellxState imaging features by perturbation and export "
            "a PRESAGE-compatible pickle DataFrame."
        )
    )
    parser.add_argument(
        "--imaging-zarr-path",
        type=Path,
        default=Path(DEFAULT_IMAGING_ZARR),
        help="Input imaging AnnData zarr path.",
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
        "--control-label",
        type=str,
        default="NTC",
        help="Perturbation label to exclude before aggregation.",
    )
    parser.add_argument(
        "--batch-col",
        type=str,
        default=None,
        help=(
            "Optional batch column in adata.obs. If provided, compute batch-matched "
            "(perturbation_mean - control_mean) per batch, then average by perturbation."
        ),
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "float64"],
        default="float64",
        help="Numeric dtype for exported embedding matrix.",
    )
    return parser.parse_args()


def _mean_by_group(
    matrix: np.ndarray | sp.spmatrix,
    group_indices: np.ndarray,
    n_groups: int,
    n_features: int,
    out_dtype: np.dtype[Any],
) -> np.ndarray:
    means = np.zeros((n_groups, n_features), dtype=out_dtype)
    for group_id in range(n_groups):
        rows = np.where(group_indices == group_id)[0]
        if rows.size == 0:
            continue
        if sp.issparse(matrix):
            group_mean = np.asarray(matrix[rows].mean(axis=0)).ravel()
        else:
            group_mean = np.asarray(matrix[rows]).mean(axis=0)
        means[group_id, :] = group_mean.astype(out_dtype, copy=False)
    return means


def _mean_rows(matrix: np.ndarray | sp.spmatrix, rows: np.ndarray) -> np.ndarray:
    if rows.size == 0:
        raise ValueError("Cannot compute mean on empty row selection.")
    if sp.issparse(matrix):
        return np.asarray(matrix[rows].mean(axis=0)).ravel()
    return np.asarray(matrix[rows]).mean(axis=0)


def _raw_mean_embeddings(
    matrix: np.ndarray | sp.spmatrix,
    perturbations: np.ndarray,
    n_features: int,
    out_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    unique_perts, inverse = np.unique(perturbations, return_inverse=True)
    mean_embeddings = _mean_by_group(
        matrix=matrix,
        group_indices=inverse,
        n_groups=len(unique_perts),
        n_features=n_features,
        out_dtype=out_dtype,
    )
    return unique_perts, mean_embeddings


def _batch_matched_embeddings(
    matrix: np.ndarray | sp.spmatrix,
    perturbations: np.ndarray,
    batches: np.ndarray,
    control_label: str,
    n_features: int,
    out_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    del n_features
    unique_batches = np.unique(batches)
    delta_by_pert: dict[str, list[np.ndarray]] = {}

    for batch in unique_batches:
        batch_rows = np.where(batches == batch)[0]
        batch_perts = perturbations[batch_rows]
        control_rows = batch_rows[batch_perts == control_label]
        if control_rows.size == 0:
            logging.warning(
                "Skipping batch '%s' (no control '%s').", batch, control_label
            )
            continue
        control_mean = _mean_rows(matrix, control_rows).astype(out_dtype, copy=False)
        batch_non_control = np.unique(batch_perts[batch_perts != control_label])
        for pert in batch_non_control:
            pert_rows = batch_rows[batch_perts == pert]
            pert_mean = _mean_rows(matrix, pert_rows).astype(out_dtype, copy=False)
            delta_by_pert.setdefault(str(pert), []).append(pert_mean - control_mean)

    if not delta_by_pert:
        raise ValueError(
            "No batch-matched perturbation embeddings were computed. "
            "Check batch/control labels."
        )

    unique_perts = np.array(sorted(delta_by_pert.keys()), dtype=str)
    mean_embeddings = np.vstack(
        [
            np.mean(np.vstack(delta_by_pert[pert]), axis=0).astype(out_dtype, copy=False)
            for pert in unique_perts
        ]
    )
    return unique_perts, mean_embeddings


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    if not args.imaging_zarr_path.exists():
        raise FileNotFoundError(f"Imaging zarr not found: {args.imaging_zarr_path}")

    logging.info("Loading imaging zarr: %s", args.imaging_zarr_path)
    adata = ad.read_zarr(str(args.imaging_zarr_path))

    if args.perturbation_col not in adata.obs:
        raise KeyError(
            f"Missing perturbation column '{args.perturbation_col}' in adata.obs."
        )

    perturbations_all = adata.obs[args.perturbation_col].astype(str).to_numpy()
    matrix = adata.X
    feature_names = adata.var_names.astype(str).to_numpy()

    out_dtype = np.dtype(np.float64 if args.dtype == "float64" else np.float32)
    if args.batch_col is None:
        keep_mask = perturbations_all != args.control_label
        if not np.any(keep_mask):
            raise ValueError(
                f"No non-control rows left after filtering control_label='{args.control_label}'."
            )
        perturbations = perturbations_all[keep_mask]
        matrix_used = matrix[keep_mask]
        unique_perts, mean_embeddings = _raw_mean_embeddings(
            matrix=matrix_used,
            perturbations=perturbations,
            n_features=len(feature_names),
            out_dtype=out_dtype,
        )
        logging.info(
            "Computed raw means: %s perturbations x %s features.",
            len(unique_perts),
            len(feature_names),
        )
    else:
        if args.batch_col not in adata.obs:
            available = ", ".join(map(str, adata.obs.columns.tolist()))
            raise KeyError(
                f"Missing batch column '{args.batch_col}' in adata.obs. "
                f"Available columns: {available}"
            )
        batches = adata.obs[args.batch_col].astype(str).to_numpy()
        unique_perts, mean_embeddings = _batch_matched_embeddings(
            matrix=matrix,
            perturbations=perturbations_all,
            batches=batches,
            control_label=args.control_label,
            n_features=len(feature_names),
            out_dtype=out_dtype,
        )
        logging.info(
            "Computed batch-matched means: %s perturbations x %s features.",
            len(unique_perts),
            len(feature_names),
        )

    df = pd.DataFrame(mean_embeddings, index=unique_perts, columns=feature_names)
    if not df.index.is_unique:
        raise ValueError("Output index is not unique; cannot build PRESAGE embedding table.")
    df.sort_index(inplace=True)

    args.output_pkl.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(args.output_pkl)

    logging.info("Saved PRESAGE embedding pickle: %s", args.output_pkl)
    logging.info("Output shape: %s", df.shape)
    logging.info("Output dtype: %s", df.dtypes.iloc[0])


if __name__ == "__main__":
    main()
