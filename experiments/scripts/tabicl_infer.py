"""Hydra script for fold-wise multimodal TabICL inference."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, cast

import anndata as ad  # type: ignore[import-untyped]
import hydra
import numpy as np
import scanpy as sc  # type: ignore[import-untyped]
from omegaconf import DictConfig, OmegaConf
from sklearn.decomposition import PCA  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
from ops_multi_modal.utils import (  # type: ignore[import-untyped]
    resolve_split_folds,
    to_dense_float32,
)

try:
    from tabicl import TabICLRegressor  # type: ignore[import-untyped]
except ImportError as exc:  # pragma: no cover - import validated at runtime
    TabICLRegressor = None  # type: ignore[assignment]
    _TABICL_IMPORT_ERROR: ImportError | None = exc
else:
    _TABICL_IMPORT_ERROR = None

log = logging.getLogger(__name__)


def _require_tabicl() -> Any:
    """Return TabICLRegressor class or raise a runtime dependency error."""
    if TabICLRegressor is None:
        raise ImportError(
            "Missing dependency `tabicl`. Install it in the active environment before "
            "running TabICL inference."
        ) from _TABICL_IMPORT_ERROR
    return TabICLRegressor


def _build_rna_logfc_adata(
    rna_zarr_path: str | Path,
    perturbation_key: str,
    batch_key: str,
    control_label: str,
) -> ad.AnnData:
    """Replicate RNA preprocessing to produce perturbation-level logFC matrix."""
    log.info("Loading AnnData from %s", rna_zarr_path)
    adata = ad.read_zarr(rna_zarr_path)
    for key in [perturbation_key, batch_key]:
        if key not in adata.obs:
            raise KeyError(f"Required obs key '{key}' not found in input AnnData.")

    log.info("Building pseudobulk aggregate by [%s, %s].", perturbation_key, batch_key)
    pseudobulk = sc.get.aggregate(
        adata,
        by=[perturbation_key, batch_key],
        func=["sum", "count_nonzero"],
    )
    pseudobulk.X = pseudobulk.layers["sum"]
    sc.pp.normalize_total(pseudobulk, inplace=True)
    sc.pp.log1p(pseudobulk)

    perturb_labels = pseudobulk.obs[perturbation_key].astype(str).to_numpy()
    batch_labels = pseudobulk.obs[batch_key].astype(str).to_numpy()
    perturb_matrix = to_dense_float32(pseudobulk.X)

    is_control = perturb_labels == control_label
    if not np.any(is_control):
        raise ValueError(
            f"Control label '{control_label}' not present in '{perturbation_key}'."
        )

    control_by_batch: dict[str, np.ndarray] = {}
    for batch in np.unique(batch_labels):
        control_rows = np.flatnonzero(is_control & (batch_labels == batch))
        if len(control_rows) != 1:
            raise ValueError(
                f"Expected exactly one control pseudobulk row for batch '{batch}', "
                f"found {len(control_rows)}."
            )
        control_by_batch[str(batch)] = perturb_matrix[control_rows[0]]

    keep_rows = np.flatnonzero(~is_control)
    pert_rows = perturb_matrix[keep_rows].copy()
    pert_obs = pseudobulk.obs.iloc[keep_rows].copy()
    pert_batches = pert_obs[batch_key].astype(str).to_numpy()
    for i, batch in enumerate(pert_batches):
        pert_rows[i] = pert_rows[i] - control_by_batch[str(batch)]

    pert_pseudobulk = ad.AnnData(
        X=pert_rows,
        obs=pert_obs,
        var=pseudobulk.var.copy(),
    )
    pert_pseudobulk.obs_names = pert_obs.index.astype(str)
    pert_pseudobulk.var_names = pseudobulk.var_names.copy()

    log.info("Aggregating perturbation means after control subtraction.")
    adata_logfc = sc.get.aggregate(
        pert_pseudobulk,
        by=[perturbation_key],
        func=["mean"],
    )
    return adata_logfc


def _build_representation_logfc_adata(
    representation_zarr_path: str | Path,
    perturbation_key: str,
    control_label: str,
    control_strategy: str,
    batch_key: str | None,
) -> ad.AnnData:
    """Build perturbation-level representation matrix with control subtraction."""
    log.info("Loading representation AnnData from %s", representation_zarr_path)
    adata = ad.read_zarr(representation_zarr_path)
    if perturbation_key not in adata.obs:
        raise KeyError(
            f"Required obs key '{perturbation_key}' not found in representation AnnData."
        )

    strategy = control_strategy.strip().lower()
    if strategy not in {"global_mean", "batch_mean"}:
        raise ValueError(
            "preprocessing.representation_control_strategy must be one of "
            "{'global_mean', 'batch_mean'}."
        )

    if strategy == "global_mean":
        pert = adata[adata.obs[perturbation_key].astype(str) != control_label].copy()
        ctrl = adata[adata.obs[perturbation_key].astype(str) == control_label].copy()
        if ctrl.n_obs == 0:
            raise ValueError(
                f"Control label '{control_label}' missing in representation AnnData."
            )
        pert_agg = sc.get.aggregate(pert, by=[perturbation_key], func=["mean"])
        ctrl_agg = sc.get.aggregate(ctrl, by=[perturbation_key], func=["mean"])
        if "mean" not in pert_agg.layers or "mean" not in ctrl_agg.layers:
            raise ValueError("Expected 'mean' layer after representation aggregation.")
        ctrl_mean = to_dense_float32(ctrl_agg.layers["mean"]).mean(axis=0, keepdims=True)
        pert_agg.X = to_dense_float32(pert_agg.layers["mean"]) - ctrl_mean
        return pert_agg

    if batch_key is None:
        raise ValueError(
            "preprocessing.representation_batch_key is required when "
            "preprocessing.representation_control_strategy=batch_mean."
        )
    if batch_key not in adata.obs:
        raise KeyError(
            f"Required obs key '{batch_key}' not found in representation AnnData."
        )
    pseudobulk = sc.get.aggregate(
        adata,
        by=[perturbation_key, batch_key],
        func=["mean"],
    )
    if "mean" not in pseudobulk.layers:
        raise ValueError("Expected 'mean' layer in representation pseudobulk AnnData.")
    matrix = to_dense_float32(pseudobulk.layers["mean"])
    perturb_labels = pseudobulk.obs[perturbation_key].astype(str).to_numpy()
    batch_labels = pseudobulk.obs[batch_key].astype(str).to_numpy()
    is_control = perturb_labels == control_label
    if not np.any(is_control):
        raise ValueError(
            f"Control label '{control_label}' missing in representation AnnData."
        )

    control_by_batch: dict[str, np.ndarray] = {}
    for batch in np.unique(batch_labels):
        control_rows = np.flatnonzero(is_control & (batch_labels == batch))
        if len(control_rows) != 1:
            raise ValueError(
                f"Expected one control row in representation pseudobulk for batch "
                f"'{batch}', found {len(control_rows)}."
            )
        control_by_batch[str(batch)] = matrix[control_rows[0]]

    keep_rows = np.flatnonzero(~is_control)
    pert_rows = matrix[keep_rows].copy()
    pert_obs = pseudobulk.obs.iloc[keep_rows].copy()
    pert_batches = pert_obs[batch_key].astype(str).to_numpy()
    for i, batch in enumerate(pert_batches):
        pert_rows[i] = pert_rows[i] - control_by_batch[str(batch)]

    pert_pseudobulk = ad.AnnData(
        X=pert_rows,
        obs=pert_obs,
        var=pseudobulk.var.copy(),
    )
    pert_pseudobulk.obs_names = pert_obs.index.astype(str)
    pert_pseudobulk.var_names = pseudobulk.var_names.copy()
    return sc.get.aggregate(
        pert_pseudobulk,
        by=[perturbation_key],
        func=["mean"],
    )


def _unique_row_index_by_perturbation(
    labels: np.ndarray,
    perturbation_source: str,
) -> dict[str, int]:
    """Index perturbation labels to unique row IDs."""
    index: dict[str, int] = {}
    for row_idx, label in enumerate(labels.astype(str).tolist()):
        if label in index:
            raise ValueError(
                f"Perturbation '{label}' appears multiple times in {perturbation_source}."
            )
        index[label] = row_idx
    return index


def _align_modalities_by_perturbation(
    gene_adata: ad.AnnData,
    representation_adata: ad.AnnData,
    perturbation_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align representation and target matrices to identical perturbation ordering."""
    if "mean" not in gene_adata.layers:
        raise ValueError("Expected 'mean' layer in gene AnnData after aggregation.")
    if "mean" not in representation_adata.layers:
        raise ValueError("Expected 'mean' layer in representation AnnData.")

    gene_labels = gene_adata.obs[perturbation_key].astype(str).to_numpy()
    rep_labels = representation_adata.obs[perturbation_key].astype(str).to_numpy()
    gene_index = _unique_row_index_by_perturbation(gene_labels, "gene_adata")
    rep_index = _unique_row_index_by_perturbation(rep_labels, "representation_adata")

    missing_from_rep = sorted(set(gene_index) - set(rep_index))
    missing_from_gene = sorted(set(rep_index) - set(gene_index))
    if missing_from_rep or missing_from_gene:
        raise ValueError(
            "Representation and gene perturbation sets must match exactly. "
            f"missing_from_rep={missing_from_rep[:10]}, "
            f"missing_from_gene={missing_from_gene[:10]}"
        )

    ordered_perts = sorted(gene_index.keys())
    gene_rows = np.asarray([gene_index[p] for p in ordered_perts], dtype=np.int64)
    rep_rows = np.asarray([rep_index[p] for p in ordered_perts], dtype=np.int64)

    gene_matrix = to_dense_float32(gene_adata.layers["mean"])[gene_rows]
    rep_matrix = to_dense_float32(representation_adata.layers["mean"])[rep_rows]
    pert_labels = np.asarray(ordered_perts, dtype=str)
    return rep_matrix, gene_matrix, pert_labels


def _resolve_target_component_indices(
    cfg: DictConfig, n_components: int
) -> np.ndarray:
    """Resolve target PCA components from config."""
    indices = np.arange(n_components, dtype=np.int64)
    max_components = cfg.execution.get("max_components")
    if max_components is not None:
        max_components_int = int(max_components)
        if max_components_int <= 0:
            raise ValueError(
                "execution.max_components must be positive when provided."
            )
        if max_components_int > n_components:
            raise ValueError(
                "execution.max_components cannot exceed pca.n_components."
            )
        indices = indices[:max_components_int]
    return indices


def _run_single_fold(
    representation_matrix: np.ndarray,
    gene_matrix: np.ndarray,
    pert_labels: np.ndarray,
    fold: dict[str, list[str]],
    pca_n_components: int,
    target_component_indices: np.ndarray,
    scale_representation: bool,
    scale_genes: bool,
) -> dict[str, Any]:
    """Run fold-wise TabICL loop from representation features to gene PCA components."""
    train_set = set(fold["train"])
    val_set = set(fold["val"])
    test_set = set(fold["test"])

    train_idx = np.flatnonzero(np.isin(pert_labels, np.array(sorted(train_set))))
    val_idx = np.flatnonzero(np.isin(pert_labels, np.array(sorted(val_set))))
    test_idx = np.flatnonzero(np.isin(pert_labels, np.array(sorted(test_set))))

    if len(train_idx) == 0:
        raise ValueError("Fold train split has zero perturbations in adata_logfc.")
    if len(val_idx) == 0:
        raise ValueError("Fold val split has zero perturbations in adata_logfc.")
    if len(test_idx) == 0:
        raise ValueError("Fold test split has zero perturbations in adata_logfc.")

    rep_train = representation_matrix[train_idx]
    rep_val = representation_matrix[val_idx]
    rep_test = representation_matrix[test_idx]
    gene_train = gene_matrix[train_idx]
    gene_val = gene_matrix[val_idx]
    gene_test = gene_matrix[test_idx]

    max_valid_components = min(
        rep_train.shape[0],
        rep_train.shape[1],
        gene_train.shape[0],
        gene_train.shape[1],
    )
    if pca_n_components > max_valid_components:
        raise ValueError(
            f"pca.n_components={pca_n_components} exceeds fold constraints "
            f"(max={max_valid_components})."
        )

    if scale_representation:
        rep_scaler = StandardScaler()
        rep_train_scaled = rep_scaler.fit_transform(rep_train)
        rep_val_scaled = rep_scaler.transform(rep_val)
        rep_test_scaled = rep_scaler.transform(rep_test)
    else:
        rep_scaler = None
        rep_train_scaled = rep_train
        rep_val_scaled = rep_val
        rep_test_scaled = rep_test

    if scale_genes:
        gene_scaler = StandardScaler()
        gene_train_scaled = gene_scaler.fit_transform(gene_train)
        gene_val_scaled = gene_scaler.transform(gene_val)
        gene_test_scaled = gene_scaler.transform(gene_test)
    else:
        gene_scaler = None
        gene_train_scaled = gene_train
        gene_val_scaled = gene_val
        gene_test_scaled = gene_test

    rep_pca = PCA(n_components=pca_n_components)
    gene_pca = PCA(n_components=pca_n_components)
    rep_train_pca = rep_pca.fit_transform(rep_train_scaled)
    rep_val_pca = rep_pca.transform(rep_val_scaled)
    rep_test_pca = rep_pca.transform(rep_test_scaled)
    gene_train_pca = gene_pca.fit_transform(gene_train_scaled)
    gene_val_pca = gene_pca.transform(gene_val_scaled)
    gene_test_pca = gene_pca.transform(gene_test_scaled)

    val_pred_pca = np.empty(
        (len(val_idx), len(target_component_indices)), dtype=np.float32
    )
    val_true_pca = np.empty(
        (len(val_idx), len(target_component_indices)), dtype=np.float32
    )
    test_pred_pca = np.empty(
        (len(test_idx), len(target_component_indices)), dtype=np.float32
    )
    test_true_pca = np.empty(
        (len(test_idx), len(target_component_indices)), dtype=np.float32
    )

    log.info(
        "Running TabICL for %d target gene PCA components (train=%d, val=%d, test=%d).",
        len(target_component_indices),
        len(train_idx),
        len(val_idx),
        len(test_idx),
    )
    regressor_cls = _require_tabicl()
    for out_col, target_idx in enumerate(target_component_indices):
        y_train = gene_train_pca[:, target_idx].ravel()
        reg = regressor_cls()
        reg.fit(rep_train_pca, y_train)

        y_val = gene_val_pca[:, target_idx].ravel()
        y_test = gene_test_pca[:, target_idx].ravel()
        val_pred_pca[:, out_col] = (
            np.asarray(reg.predict(rep_val_pca)).reshape(-1).astype(np.float32)
        )
        val_true_pca[:, out_col] = y_val.astype(np.float32)
        test_pred_pca[:, out_col] = (
            np.asarray(reg.predict(rep_test_pca)).reshape(-1).astype(np.float32)
        )
        test_true_pca[:, out_col] = y_test.astype(np.float32)

    def _inverse_gene_projection(pred_pca: np.ndarray) -> np.ndarray:
        full_pca = np.zeros((pred_pca.shape[0], pca_n_components), dtype=np.float32)
        full_pca[:, target_component_indices] = pred_pca
        gene_scaled = gene_pca.inverse_transform(full_pca)
        if gene_scaler is None:
            return gene_scaled.astype(np.float32)
        return gene_scaler.inverse_transform(gene_scaled).astype(np.float32)

    val_pred = _inverse_gene_projection(val_pred_pca)
    test_pred = _inverse_gene_projection(test_pred_pca)
    return {
        "target_component_indices": target_component_indices.astype(np.int64),
        "pca_n_components": int(pca_n_components),
        "val": {
            "perturbations": pert_labels[val_idx].astype(str).tolist(),
            "predictions_pca": val_pred_pca,
            "true_values_pca": val_true_pca,
            "predictions": val_pred,
            "true_values": gene_val.astype(np.float32),
        },
        "test": {
            "perturbations": pert_labels[test_idx].astype(str).tolist(),
            "predictions_pca": test_pred_pca,
            "true_values_pca": test_true_pca,
            "predictions": test_pred,
            "true_values": gene_test.astype(np.float32),
        },
    }


def _save_outputs(
    cfg: DictConfig,
    results: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Save result artifact plus metadata JSON."""
    output_path_cfg = cfg.output.get("output_path")
    save_format = str(cfg.output.get("save_format", "pickle")).lower()
    overwrite = bool(cfg.output.get("overwrite", True))

    if save_format not in {"pickle", "npz"}:
        raise ValueError("output.save_format must be one of {'pickle', 'npz'}.")

    if output_path_cfg is None:
        output_dir = Path(str(cfg.output.get("output_dir", ".")))
        output_dir.mkdir(parents=True, exist_ok=True)
        basename = str(cfg.output.get("output_basename", "tabicl_predictions"))
        if save_format == "pickle":
            out_path = output_dir / f"{basename}.pkl"
        else:
            out_path = output_dir / f"{basename}.npz"
    else:
        out_path = Path(str(output_path_cfg))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = ".pkl" if save_format == "pickle" else ".npz"
        if out_path.suffix.lower() != suffix:
            out_path = out_path.with_suffix(suffix)

    metadata_path = out_path.with_name(f"{out_path.stem}_metadata.json")
    if save_format == "pickle":
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"Output exists and overwrite=false: {out_path}")
        payload = {"metadata": metadata, "results": results}
        with out_path.open("wb") as f:
            pickle.dump(payload, f)
    else:
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"Output exists and overwrite=false: {out_path}")
        arrays: dict[str, np.ndarray] = {}
        for fold_id, fold_data in results.items():
            arrays[f"{fold_id}_target_component_indices"] = np.asarray(
                fold_data["target_component_indices"], dtype=np.int64
            )
            arrays[f"{fold_id}_val_predictions"] = np.asarray(
                fold_data["val"]["predictions"], dtype=np.float32
            )
            arrays[f"{fold_id}_val_true_values"] = np.asarray(
                fold_data["val"]["true_values"], dtype=np.float32
            )
            arrays[f"{fold_id}_val_predictions_pca"] = np.asarray(
                fold_data["val"]["predictions_pca"], dtype=np.float32
            )
            arrays[f"{fold_id}_val_true_values_pca"] = np.asarray(
                fold_data["val"]["true_values_pca"], dtype=np.float32
            )
            arrays[f"{fold_id}_test_predictions"] = np.asarray(
                fold_data["test"]["predictions"], dtype=np.float32
            )
            arrays[f"{fold_id}_test_true_values"] = np.asarray(
                fold_data["test"]["true_values"], dtype=np.float32
            )
            arrays[f"{fold_id}_test_predictions_pca"] = np.asarray(
                fold_data["test"]["predictions_pca"], dtype=np.float32
            )
            arrays[f"{fold_id}_test_true_values_pca"] = np.asarray(
                fold_data["test"]["true_values_pca"], dtype=np.float32
            )
        np.savez_compressed(out_path, **cast(dict[str, Any], arrays))

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_path, metadata_path


def run_tabicl_inference(cfg: DictConfig) -> dict[str, Any]:
    """Run split-wise multimodal TabICL inference and persist outputs."""
    split_json_path = Path(str(cfg.data.split_json_path))
    if not split_json_path.exists():
        raise FileNotFoundError(f"Split JSON not found: {split_json_path}")

    adata_logfc_gene = _build_rna_logfc_adata(
        rna_zarr_path=cfg.data.rna_zarr_path,
        perturbation_key=str(cfg.preprocessing.perturbation_key),
        batch_key=str(cfg.preprocessing.batch_key),
        control_label=str(cfg.preprocessing.control_label),
    )
    adata_logfc_representation = _build_representation_logfc_adata(
        representation_zarr_path=cfg.data.representation_zarr_path,
        perturbation_key=str(cfg.preprocessing.perturbation_key),
        control_label=str(cfg.preprocessing.control_label),
        control_strategy=str(cfg.preprocessing.representation_control_strategy),
        batch_key=cfg.preprocessing.get("representation_batch_key"),
    )
    representation_matrix, gene_matrix, pert_labels = _align_modalities_by_perturbation(
        gene_adata=adata_logfc_gene,
        representation_adata=adata_logfc_representation,
        perturbation_key=str(cfg.preprocessing.perturbation_key),
    )
    gene_names = adata_logfc_gene.var_names.to_numpy().astype(str)

    pca_n_components = int(cfg.pca.get("n_components", 128))
    if pca_n_components <= 0:
        raise ValueError("pca.n_components must be positive.")
    target_component_indices = _resolve_target_component_indices(
        cfg=cfg,
        n_components=pca_n_components,
    )
    split_payload = json.loads(split_json_path.read_text(encoding="utf-8"))
    requested_folds = cfg.execution.get("fold_ids")
    fold_ids = None if requested_folds is None else [str(v) for v in requested_folds]
    folds = resolve_split_folds(payload=split_payload, requested_fold_ids=fold_ids)
    log.info(
        "Resolved %d fold(s), %d perturbations, %d genes (%d target components).",
        len(folds),
        gene_matrix.shape[0],
        gene_matrix.shape[1],
        len(target_component_indices),
    )

    results: dict[str, Any] = {}
    for fold_id, fold in folds.items():
        log.info("Processing fold %s", fold_id)
        results[fold_id] = _run_single_fold(
            representation_matrix=representation_matrix,
            gene_matrix=gene_matrix,
            pert_labels=pert_labels,
            fold=fold,
            pca_n_components=pca_n_components,
            target_component_indices=target_component_indices,
            scale_representation=bool(cfg.pca.get("scale_representation", True)),
            scale_genes=bool(cfg.pca.get("scale_genes", True)),
        )

    split_shapes: dict[str, dict[str, list[int]]] = {}
    for fold_id, fold_result in results.items():
        split_shapes[fold_id] = {
            "val_predictions": list(
                np.asarray(fold_result["val"]["predictions"]).shape
            ),
            "val_true_values": list(
                np.asarray(fold_result["val"]["true_values"]).shape
            ),
            "val_predictions_pca": list(
                np.asarray(fold_result["val"]["predictions_pca"]).shape
            ),
            "val_true_values_pca": list(
                np.asarray(fold_result["val"]["true_values_pca"]).shape
            ),
            "test_predictions": list(
                np.asarray(fold_result["test"]["predictions"]).shape
            ),
            "test_true_values": list(
                np.asarray(fold_result["test"]["true_values"]).shape
            ),
            "test_predictions_pca": list(
                np.asarray(fold_result["test"]["predictions_pca"]).shape
            ),
            "test_true_values_pca": list(
                np.asarray(fold_result["test"]["true_values_pca"]).shape
            ),
        }

    metadata = {
        "rna_zarr_path": str(cfg.data.rna_zarr_path),
        "representation_zarr_path": str(cfg.data.representation_zarr_path),
        "split_json_path": str(split_json_path),
        "perturbation_key": str(cfg.preprocessing.perturbation_key),
        "batch_key": str(cfg.preprocessing.batch_key),
        "control_label": str(cfg.preprocessing.control_label),
        "representation_batch_key": cfg.preprocessing.get("representation_batch_key"),
        "representation_control_strategy": str(
            cfg.preprocessing.representation_control_strategy
        ),
        "pca_n_components": pca_n_components,
        "target_component_indices": target_component_indices.astype(np.int64).tolist(),
        "n_target_components": len(target_component_indices),
        "scale_representation": bool(cfg.pca.get("scale_representation", True)),
        "scale_genes": bool(cfg.pca.get("scale_genes", True)),
        "fold_ids": list(results.keys()),
        "target_gene_names": [str(v) for v in gene_names.tolist()],
        "n_perturbations": int(gene_matrix.shape[0]),
        "n_genes": int(gene_matrix.shape[1]),
        "n_representation_features": int(representation_matrix.shape[1]),
        "split_shapes": split_shapes,
    }
    out_path, metadata_path = _save_outputs(cfg=cfg, results=results, metadata=metadata)
    log.info("Saved TabICL predictions to %s", out_path)
    log.info("Saved metadata to %s", metadata_path)
    return {
        "output_path": str(out_path),
        "metadata_path": str(metadata_path),
        "fold_ids": list(results.keys()),
        "n_target_components": len(target_component_indices),
    }


@hydra.main(version_base=None, config_path="../configs", config_name="tabicl_inference")
def main(cfg: DictConfig) -> None:
    """Run TabICL inference from Hydra config."""
    log.info("Starting TabICL inference.")
    log.info("Configuration:\n%s", OmegaConf.to_yaml(cfg))
    run_info = run_tabicl_inference(cfg)
    log.info("Completed TabICL inference: %s", run_info)


if __name__ == "__main__":
    main()
