"""Multiview TabICL model integrated with the train.py entrypoint."""

from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any, Mapping

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import scanpy as sc  # type: ignore[import-untyped]
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn.decomposition import PCA  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
from tabicl import TabICLRegressor  # type: ignore[import-untyped]

from ops_multi_modal.evaluation import (
    PresageEvaluatorWrapper,
    compute_or_load_presage_degs,
)
from ops_multi_modal.models.base import BaseModel
from ops_multi_modal.utils import (
    load_split_json,
    normalize_perturbation_label,
    to_dense_float32,
)

log = logging.getLogger(__name__)


def _mean_over_quantiles(quantiles: np.ndarray) -> np.ndarray:
    """Return point estimate as mean across quantile axis."""
    if quantiles.ndim != 3:
        raise ValueError("Expected quantiles with shape (n_samples, n_quantiles, n_targets).")
    return np.mean(quantiles, axis=1).astype(np.float32)


def _to_json_safe(value: Any) -> Any:
    """Recursively convert numpy values to JSON-serializable Python types."""
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _normalize_labels(labels: list[str], control_label: str) -> list[str]:
    """Normalize perturbation labels with PRESAGE-compatible mapping."""
    return [normalize_perturbation_label(x, control_label) for x in labels]


def _split_labels_for_modality(
    split_labels: Mapping[str, list[str]],
    available_labels: set[str],
    control_label: str,
) -> dict[str, list[str]]:
    """Filter split labels to perturbations available for one modality."""
    out: dict[str, list[str]] = {}
    for split_name in ("train", "val", "test"):
        normalized = _normalize_labels(list(split_labels[split_name]), control_label)
        out[split_name] = sorted([x for x in normalized if x in available_labels])
    return out


def _fuse_uniform_split(
    per_modality: Mapping[str, dict[str, Any]],
    split_name: str,
    gene_index: Mapping[str, int],
    gene_matrix: np.ndarray,
) -> dict[str, Any]:
    """Fuse per-modality point predictions by uniform averaging over available views."""
    split_union = sorted(
        {
            pert
            for modality_result in per_modality.values()
            for pert in modality_result[split_name]["perturbations"]
        }
    )
    if not split_union:
        return {
            "perturbations": [],
            "predictions": np.zeros((0, gene_matrix.shape[1]), dtype=np.float32),
            "true_values": np.zeros((0, gene_matrix.shape[1]), dtype=np.float32),
            "quantiles": np.zeros((0, 0, gene_matrix.shape[1]), dtype=np.float32),
            "coverage": {},
            "n_modalities_used": np.zeros((0,), dtype=np.int64),
        }

    first_modality = next(iter(per_modality.values()))
    n_genes = np.asarray(first_modality[split_name]["predictions"]).shape[1]
    n_quantiles = np.asarray(first_modality[split_name]["quantiles"]).shape[1]

    predictions = np.zeros((len(split_union), n_genes), dtype=np.float32)
    quantiles = np.zeros((len(split_union), n_quantiles, n_genes), dtype=np.float32)
    true_values = np.zeros((len(split_union), n_genes), dtype=np.float32)
    n_modalities_used = np.zeros((len(split_union),), dtype=np.int64)
    coverage: dict[str, dict[str, Any]] = {}

    per_modality_index: dict[str, dict[str, int]] = {}
    for modality_name, modality_result in per_modality.items():
        perts = modality_result[split_name]["perturbations"]
        per_modality_index[modality_name] = {p: i for i, p in enumerate(perts)}

    for row_idx, pert in enumerate(split_union):
        available = []
        pred_stack: list[np.ndarray] = []
        quant_stack: list[np.ndarray] = []
        for modality_name, modality_result in per_modality.items():
            idx = per_modality_index[modality_name].get(pert)
            if idx is None:
                continue
            pred_stack.append(np.asarray(modality_result[split_name]["predictions"])[idx])
            quant_stack.append(np.asarray(modality_result[split_name]["quantiles"])[idx])
            available.append(modality_name)

        if not pred_stack:
            continue
        predictions[row_idx] = np.mean(np.vstack(pred_stack), axis=0).astype(np.float32)
        quantiles[row_idx] = np.mean(np.stack(quant_stack, axis=0), axis=0).astype(np.float32)
        n_modalities_used[row_idx] = len(available)
        true_values[row_idx] = gene_matrix[gene_index[pert]].astype(np.float32)
        coverage[pert] = {
            "available_modalities": available,
            "n_available": len(available),
        }

    valid = n_modalities_used > 0
    return {
        "perturbations": [split_union[i] for i in np.flatnonzero(valid)],
        "predictions": predictions[valid].astype(np.float32),
        "true_values": true_values[valid].astype(np.float32),
        "quantiles": quantiles[valid].astype(np.float32),
        "coverage": {k: coverage[k] for k in split_union if k in coverage},
        "n_modalities_used": n_modalities_used[valid].astype(np.int64),
    }


def _build_rna_logfc_adata(
    adata: ad.AnnData,
    perturbation_key: str,
    batch_key: str | None,
    control_label: str,
) -> ad.AnnData:
    """Replicate RNA preprocessing to produce perturbation-level logFC matrix."""
    if perturbation_key not in adata.obs:
        raise KeyError(f"Required obs key '{perturbation_key}' not found in input AnnData.")

    has_batch = bool(batch_key) and str(batch_key) in adata.obs
    if has_batch:
        key = str(batch_key)
        log.info("[TabICL] Building RNA logFC with per-batch controls using batch_key='%s'", key)
        pseudobulk = sc.get.aggregate(
            adata,
            by=[perturbation_key, key],
            func=["sum", "count_nonzero"],
        )
    else:
        if batch_key not in (None, "", "None"):
            log.warning(
                "[TabICL] batch_key='%s' not found in AnnData.obs; falling back to global-control logFC.",
                str(batch_key),
            )
        else:
            log.info("[TabICL] Building RNA logFC with global control (no batch correction).")
        pseudobulk = sc.get.aggregate(
            adata,
            by=[perturbation_key],
            func=["sum", "count_nonzero"],
        )
    pseudobulk.X = pseudobulk.layers["sum"]
    sc.pp.normalize_total(pseudobulk, inplace=True)
    sc.pp.log1p(pseudobulk)

    perturb_labels = pseudobulk.obs[perturbation_key].astype(str).to_numpy()
    perturb_matrix = to_dense_float32(pseudobulk.X)

    is_control = perturb_labels == control_label
    if not np.any(is_control):
        raise ValueError(
            f"Control label '{control_label}' not present in '{perturbation_key}'."
        )

    keep_rows = np.flatnonzero(~is_control)
    pert_rows = perturb_matrix[keep_rows].copy()
    pert_obs = pseudobulk.obs.iloc[keep_rows].copy()

    if has_batch:
        key = str(batch_key)
        batch_labels = pseudobulk.obs[key].astype(str).to_numpy()
        control_by_batch: dict[str, np.ndarray] = {}
        for batch in np.unique(batch_labels):
            control_rows = np.flatnonzero(is_control & (batch_labels == batch))
            if len(control_rows) != 1:
                raise ValueError(
                    f"Expected exactly one control pseudobulk row for batch '{batch}', "
                    f"found {len(control_rows)}."
                )
            control_by_batch[str(batch)] = perturb_matrix[control_rows[0]]

        pert_batches = pert_obs[key].astype(str).to_numpy()
        for i, batch in enumerate(pert_batches):
            pert_rows[i] = pert_rows[i] - control_by_batch[str(batch)]
    else:
        control_rows = np.flatnonzero(is_control)
        control_profile = np.mean(perturb_matrix[control_rows], axis=0, dtype=np.float32)
        pert_rows = pert_rows - control_profile.astype(np.float32)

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


def _build_pickle_modality_table(
    pkl_path: str | Path,
    control_label: str,
) -> dict[str, np.ndarray]:
    """Load gene-indexed feature table from pickle and normalize index labels."""
    table = pd.read_pickle(pkl_path)
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame at {pkl_path}, got {type(table)}.")
    if table.empty:
        raise ValueError(f"Embedding pickle is empty: {pkl_path}")

    normalized_index = [
        normalize_perturbation_label(str(label), control_label) for label in table.index
    ]
    table = table.copy()
    table.index = normalized_index
    keep_mask = ~pd.Index(table.index).duplicated(keep="first")
    table = table.loc[keep_mask]
    table = table.sort_index()

    values = np.asarray(table.values, dtype=np.float32)
    return {
        str(label): values[i]
        for i, label in enumerate(table.index.astype(str).tolist())
    }


def _resolve_eval_aux_files(presage_data_root: Path | None, dataset_name: str, seed: int) -> dict[str, str]:
    """Resolve optional evaluator auxiliary files from the PRESAGE data tree."""
    if presage_data_root is None:
        return {
            "geneset_file": "None",
            "perturbation_cluster_file": "None",
            "ncells_per_perturbation_file": "None",
        }
    base = presage_data_root / dataset_name
    files = {
        "geneset_file": base / "virtual.screen.genesets.json",
        "perturbation_cluster_file": base / "eval.stratification.clusters.json",
        "ncells_per_perturbation_file": base / f"ncells_per_perturbation_seed_{seed}.json",
    }
    return {
        key: str(path) if path.exists() else "None"
        for key, path in files.items()
    }


def _validate_split_disjointness(
    fold_splits: Mapping[str, list[str]],
    strict: bool,
) -> None:
    """Ensure train/val/test perturbation labels are disjoint."""
    train = set(fold_splits["train"])
    val = set(fold_splits["val"])
    test = set(fold_splits["test"])
    overlap_train_val = sorted(train & val)
    overlap_train_test = sorted(train & test)
    overlap_val_test = sorted(val & test)
    if overlap_train_val or overlap_train_test or overlap_val_test:
        msg = (
            "Detected overlap across train/val/test splits after normalization: "
            f"train_val={overlap_train_val[:10]}, "
            f"train_test={overlap_train_test[:10]}, "
            f"val_test={overlap_val_test[:10]}"
        )
        if strict:
            raise ValueError(msg)
        log.warning(msg)


def _validate_eval_payload(
    split_name: str,
    split_payload: Mapping[str, Any],
    fold_split_labels: set[str],
    train_labels: set[str],
    strict: bool,
) -> None:
    """Validate that evaluation arrays and perturbations match held-out split labels."""
    preds = np.asarray(split_payload["predictions"])
    tgts = np.asarray(split_payload["true_values"])
    perts = [str(p) for p in split_payload["perturbations"]]
    if preds.shape != tgts.shape:
        raise ValueError(
            f"{split_name} predictions/targets shape mismatch: {preds.shape} vs {tgts.shape}"
        )
    if preds.shape[0] != len(perts):
        raise ValueError(
            f"{split_name} row count mismatch between arrays and perturbation labels."
        )

    split_set = set(perts)
    leakage = sorted(split_set & train_labels)
    if leakage:
        msg = f"{split_name} contains training perturbations (first 10): {leakage[:10]}"
        if strict:
            raise ValueError(msg)
        log.warning(msg)

    invalid = sorted(split_set - fold_split_labels)
    if invalid:
        msg = f"{split_name} contains perturbations outside split labels (first 10): {invalid[:10]}"
        if strict:
            raise ValueError(msg)
        log.warning(msg)

    dropped = sorted(fold_split_labels - split_set)
    log.info(
        "[TabICL] %s eval integrity: n_eval=%d n_expected=%d n_dropped=%d n_leakage=%d",
        split_name,
        len(split_set),
        len(fold_split_labels),
        len(dropped),
        len(leakage),
    )


class TabICLMultiviewModel(BaseModel):
    """Multiview TabICL model with PRESAGE-compatible val/test evaluation."""

    def __init__(
        self,
        modality: str = "transcriptomics",
        split_json_path: str | None = None,
        split_id: int = 0,
        control_label: str = "NTC",
        perturbation_key: str = "perturbation",
        batch_key: str | None = "Batch",
        pca_n_components: int = 128,
        scale_representation: bool = True,
        scale_genes: bool = True,
        quantile_alphas: list[float] | None = None,
        modality_pickle_paths: Mapping[str, Any] | None = None,
        presage_data_root: str | None = "/hpc/projects/icd.fast.ops/multpert/presage/data",
        degs_cache_dir: str | None = None,
        batch_size: int = 128,
        max_epochs: int = 1,
        accelerator: str = "auto",
        devices: str = "auto",
        log_raw_eval_metrics: bool = False,
        log_progress_every_components: int = 10,
        log_timing: bool = True,
        log_device_info: bool = True,
        strict_split_checks: bool = True,
    ) -> None:
        super().__init__(modality=modality)
        self.split_json_path = (
            Path(str(split_json_path)) if split_json_path not in (None, "") else None
        )
        self.split_id = int(split_id)
        self.control_label = control_label
        self.perturbation_key = perturbation_key
        self.batch_key = (
            str(batch_key) if batch_key not in (None, "", "None") else None
        )
        self.pca_n_components = int(pca_n_components)
        self.scale_representation = bool(scale_representation)
        self.scale_genes = bool(scale_genes)
        self.quantile_alphas = (
            [0.1, 0.5, 0.9] if quantile_alphas is None else [float(a) for a in quantile_alphas]
        )
        self.modality_pickle_paths = self._coerce_modality_mapping(modality_pickle_paths)
        self.presage_data_root = (
            Path(str(presage_data_root))
            if presage_data_root not in (None, "None", "")
            else None
        )
        self.degs_cache_dir = (
            Path(str(degs_cache_dir)) if degs_cache_dir not in (None, "None", "") else None
        )
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.accelerator = accelerator
        self.devices = devices
        self.log_raw_eval_metrics = bool(log_raw_eval_metrics)
        self.log_progress_every_components = max(1, int(log_progress_every_components))
        self.log_timing = bool(log_timing)
        self.log_device_info = bool(log_device_info)
        self.strict_split_checks = bool(strict_split_checks)
        self._last_run_payload: dict[str, Any] | None = None

    @staticmethod
    def _coerce_modality_mapping(mapping: Mapping[str, Any] | DictConfig | None) -> dict[str, str]:
        if mapping is None:
            return {}
        if isinstance(mapping, DictConfig):
            resolved = OmegaConf.to_container(mapping, resolve=True)
        else:
            resolved = dict(mapping)
        if not isinstance(resolved, dict):
            raise TypeError("modality_pickle_paths must resolve to a mapping.")
        out: dict[str, str] = {}
        for key, value in resolved.items():
            out[str(key)] = str(value)
        return out

    @staticmethod
    def _log_metrics(logger: Any | None, metrics: dict[str, float], step: int) -> None:
        if logger is None:
            return
        try:
            if hasattr(logger, "log_metrics"):
                logger.log_metrics(metrics=metrics, step=step)
                return
            experiment = getattr(logger, "experiment", None)
            if experiment is not None and hasattr(experiment, "log"):
                payload = dict(metrics)
                payload["step"] = step
                experiment.log(payload)
        except Exception as exc:  # pragma: no cover - defensive logging
            log.warning("Metric logging failed at step %s: %s", step, exc)

    @staticmethod
    def _sanitize_metric_key(key: str) -> str:
        """Sanitize metric names for logger backends like W&B."""
        return str(key).replace("/", "_").replace(" ", "_")

    def _build_metric_log_payload(
        self, prefix: str, metrics: dict[str, Any]
    ) -> dict[str, float]:
        payload: dict[str, float] = {}
        for key, value in metrics.items():
            if not isinstance(value, (int, float, np.integer, np.floating)):
                continue
            metric_key = self._sanitize_metric_key(key)
            payload[f"{prefix}/{metric_key}"] = float(value)
        return payload

    def _prepare_adata_from_datamodule(self, datamodule: Any) -> ad.AnnData:
        if getattr(datamodule, "adata_rna", None) is not None:
            adata = datamodule.adata_rna.copy()
        elif getattr(datamodule, "data_file_path", None):
            path = Path(str(datamodule.data_file_path))
            adata = ad.read_zarr(path) if path.is_dir() or path.suffix == ".zarr" else ad.read_h5ad(path)
        else:
            raise ValueError(
                "Datamodule must expose `adata_rna` or `data_file_path` for TabICL multiview."
            )

        perturbation_col = getattr(datamodule, "perturbation_col", self.perturbation_key)
        if perturbation_col not in adata.obs:
            raise KeyError(f"Missing perturbation column '{perturbation_col}' in AnnData.")
        adata.obs[self.perturbation_key] = adata.obs[perturbation_col].astype(str).map(
            lambda x: normalize_perturbation_label(x, self.control_label)
        )
        if self.control_label not in set(adata.obs[self.perturbation_key].astype(str).tolist()):
            raise ValueError(
                f"Control label '{self.control_label}' missing in provided AnnData."
            )
        return adata

    def _fit_single_modality(
        self,
        modality_name: str,
        feature_map: Mapping[str, np.ndarray],
        fold_splits: dict[str, list[str]],
        gene_index: Mapping[str, int],
        gene_matrix: np.ndarray,
    ) -> dict[str, Any]:
        modality_start = time.perf_counter()
        available = set(feature_map.keys()) & set(gene_index.keys())
        split_labels = _split_labels_for_modality(
            split_labels=fold_splits,
            available_labels=available,
            control_label=self.control_label,
        )
        log.info(
            "[TabICL][%s] overlap counts: train=%d val=%d test=%d (available=%d)",
            modality_name,
            len(split_labels["train"]),
            len(split_labels["val"]),
            len(split_labels["test"]),
            len(available),
        )
        train_labels = split_labels["train"]
        if not train_labels:
            raise ValueError("No train perturbations available for this modality.")

        x_train = np.vstack([feature_map[p] for p in train_labels]).astype(np.float32)
        y_train = np.vstack([gene_matrix[gene_index[p]] for p in train_labels]).astype(np.float32)

        max_valid = min(x_train.shape[0], x_train.shape[1], y_train.shape[0], y_train.shape[1])
        if max_valid <= 1:
            raise ValueError("Insufficient train samples/features for PCA + TabICL.")
        pca_n_components = min(int(self.pca_n_components), int(max_valid))
        log.info(
            "[TabICL][%s] feature_dim=%d train_n=%d pca_components=%d",
            modality_name,
            x_train.shape[1],
            x_train.shape[0],
            pca_n_components,
        )

        rep_scaler = StandardScaler() if self.scale_representation else None
        gene_scaler = StandardScaler() if self.scale_genes else None

        x_train_scaled = rep_scaler.fit_transform(x_train) if rep_scaler is not None else x_train
        y_train_scaled = gene_scaler.fit_transform(y_train) if gene_scaler is not None else y_train

        rep_pca = PCA(n_components=pca_n_components)
        gene_pca = PCA(n_components=pca_n_components)
        x_train_pca = rep_pca.fit_transform(x_train_scaled)
        y_train_pca = gene_pca.fit_transform(y_train_scaled)
        regressor_cls = TabICLRegressor

        # Train perturbations are context only for TabICL ICL.
        # We only produce predictions for held-out query splits.
        split_tables: dict[str, dict[str, Any]] = {}
        split_payloads: dict[str, dict[str, Any]] = {}
        for split_name in ("val", "test"):
            labels = split_labels[split_name]
            if not labels:
                split_tables[split_name] = {
                    "perturbations": [],
                    "predictions": np.zeros((0, gene_matrix.shape[1]), dtype=np.float32),
                    "true_values": np.zeros((0, gene_matrix.shape[1]), dtype=np.float32),
                    "quantiles": np.zeros(
                        (0, len(self.quantile_alphas), gene_matrix.shape[1]), dtype=np.float32
                    ),
                }
                continue

            # Query split data is projected with the same preprocessing/PCA fit on train context.
            x_query = np.vstack([feature_map[p] for p in labels]).astype(np.float32)
            y_true = np.vstack([gene_matrix[gene_index[p]] for p in labels]).astype(np.float32)
            x_query_scaled = rep_scaler.transform(x_query) if rep_scaler is not None else x_query
            x_query_pca = rep_pca.transform(x_query_scaled)
            split_payloads[split_name] = {
                "labels": labels,
                "y_true": y_true,
                "x_query_pca": x_query_pca,
                "point_pca": np.zeros((len(labels), pca_n_components), dtype=np.float32),
                "quant_pca": np.zeros(
                    (len(labels), len(self.quantile_alphas), pca_n_components),
                    dtype=np.float32,
                ),
            }

        # Fit one regressor per target PCA component once on train context,
        # then reuse it for val/test query predictions.
        for target_idx in range(pca_n_components):
            reg = regressor_cls()
            reg.fit(x_train_pca, y_train_pca[:, target_idx].ravel())
            for payload in split_payloads.values():
                mean_pred = np.asarray(
                    reg.predict(payload["x_query_pca"], output_type="mean"),
                    dtype=np.float32,
                ).reshape(-1)
                quant_pred = np.asarray(
                    reg.predict(
                        payload["x_query_pca"],
                        output_type="quantiles",
                        alphas=self.quantile_alphas,
                    ),
                    dtype=np.float32,
                )
                if quant_pred.ndim != 2 or quant_pred.shape[1] != len(self.quantile_alphas):
                    raise ValueError("Unexpected quantile output shape from TabICL.")
                payload["point_pca"][:, target_idx] = mean_pred
                payload["quant_pca"][:, :, target_idx] = quant_pred

            done = target_idx + 1
            if done % self.log_progress_every_components == 0 or done == pca_n_components:
                log.info(
                    "[TabICL][%s] fitted context %d/%d PCA components; predicted val/test queries",
                    modality_name,
                    done,
                    pca_n_components,
                )

        for split_name, payload in split_payloads.items():
            # Inverse project PCA-space predictions back to gene-expression space.
            point_gene_scaled = gene_pca.inverse_transform(payload["point_pca"])
            point_gene = (
                gene_scaler.inverse_transform(point_gene_scaled)
                if gene_scaler is not None
                else point_gene_scaled
            )

            n_rows = len(payload["labels"])
            quant_gene = np.zeros(
                (n_rows, len(self.quantile_alphas), gene_matrix.shape[1]),
                dtype=np.float32,
            )
            for alpha_idx in range(len(self.quantile_alphas)):
                q_gene_scaled = gene_pca.inverse_transform(payload["quant_pca"][:, alpha_idx, :])
                q_gene = (
                    gene_scaler.inverse_transform(q_gene_scaled)
                    if gene_scaler is not None
                    else q_gene_scaled
                )
                quant_gene[:, alpha_idx, :] = q_gene.astype(np.float32)

            split_tables[split_name] = {
                "perturbations": payload["labels"],
                "predictions": point_gene.astype(np.float32),
                "true_values": payload["y_true"].astype(np.float32),
                "quantiles": quant_gene.astype(np.float32),
            }
            log.info(
                "[TabICL][%s][%s] complete: n_perturbations=%d",
                modality_name,
                split_name,
                len(payload["labels"]),
            )

        elapsed = time.perf_counter() - modality_start
        if self.log_timing:
            log.info("[TabICL][%s] modality elapsed %.1fs", modality_name, elapsed)

        return {
            "available_perturbations": sorted(available),
            "split_tables": split_tables,
            "split_counts": {k: len(v) for k, v in split_labels.items()},
            "pca_n_components": int(pca_n_components),
        }

    def fit(
        self,
        output_dir: str | Path,
        data_path: str | Path | None = None,
        perturbation_key: str = "perturbation",
        context_key: str | list[str] | None = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        n_cells: int | None = None,
        counts_layer: str | None = None,
        max_epochs: int | None = None,
        accelerator: str | None = None,
        devices: str | None = None,
        logger: Any | None = None,
        seed: int = 42,
        save_representations: bool = False,
        datamodule: Any | None = None,
    ) -> dict[str, Any]:
        del data_path, perturbation_key, context_key, train_ratio, val_ratio, test_ratio
        del n_cells, counts_layer, max_epochs, accelerator, devices
        del save_representations
        fit_start = time.perf_counter()
        if not self.modality_pickle_paths:
            raise ValueError("modality_pickle_paths must contain at least one modality.")
        if datamodule is None:
            raise ValueError("TabICLMultiviewModel requires an external datamodule.")
        if hasattr(datamodule, "setup"):
            log.info("[TabICL] Running datamodule.setup()...")
            datamodule.setup()

        fold_id = int(getattr(datamodule, "split_id", self.split_id))
        split_json_path_raw = getattr(datamodule, "split_json_path", str(self.split_json_path))
        split_json_path = Path(str(split_json_path_raw))
        if not split_json_path.exists():
            raise FileNotFoundError(f"Split JSON not found: {split_json_path}")
        fold_splits = load_split_json(split_json_path=split_json_path, split_id=fold_id)
        fold_splits = {
            k: _normalize_labels(v, self.control_label)
            for k, v in fold_splits.items()
        }
        _validate_split_disjointness(
            fold_splits=fold_splits,
            strict=self.strict_split_checks,
        )
        log.info(
            "[TabICL] Starting fit: fold=%d, modalities=%d, quantiles=%s, pca_n_components=%d, batch_key=%s",
            fold_id,
            len(self.modality_pickle_paths),
            self.quantile_alphas,
            self.pca_n_components,
            self.batch_key,
        )
        if self.log_device_info:
            cuda_available = torch.cuda.is_available()
            log.info(
                "[TabICL] Device visibility: cuda_available=%s cuda_device_count=%d",
                cuda_available,
                torch.cuda.device_count() if cuda_available else 0,
            )
            if cuda_available:
                device_name = torch.cuda.get_device_name(0)
                log.info("[TabICL] Primary CUDA device: %s", device_name)
            log.info(
                "[TabICL] Note: this class delegates device handling to tabicl internals; GPU usage can be bursty."
            )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        adata = self._prepare_adata_from_datamodule(datamodule=datamodule)
        log.info("[TabICL] Loaded AnnData: n_obs=%d n_vars=%d", adata.n_obs, adata.n_vars)
        adata_logfc = _build_rna_logfc_adata(
            adata=adata,
            perturbation_key=self.perturbation_key,
            batch_key=self.batch_key,
            control_label=self.control_label,
        )
        if "mean" not in adata_logfc.layers:
            raise ValueError("Expected 'mean' layer in RNA pseudobulk aggregate.")
        gene_matrix = to_dense_float32(adata_logfc.layers["mean"])
        pert_labels = adata_logfc.obs[self.perturbation_key].astype(str).to_numpy()
        gene_index = {p: i for i, p in enumerate(pert_labels.tolist())}
        gene_names = adata_logfc.var_names.astype(str).tolist()
        log.info(
            "[TabICL] Built RNA logFC table: n_perturbations=%d n_genes=%d",
            gene_matrix.shape[0],
            gene_matrix.shape[1],
        )

        modality_results: dict[str, dict[str, Any]] = {}
        dropped_modalities: dict[str, str] = {}
        for modality_name, pkl_path in self.modality_pickle_paths.items():
            log.info("[TabICL] Starting modality '%s' from %s", modality_name, pkl_path)
            try:
                feature_map = _build_pickle_modality_table(
                    pkl_path=pkl_path,
                    control_label=self.control_label,
                )
                fit_out = self._fit_single_modality(
                    modality_name=modality_name,
                    feature_map=feature_map,
                    fold_splits=fold_splits,
                    gene_index=gene_index,
                    gene_matrix=gene_matrix,
                )
                modality_results[modality_name] = {
                    "path": str(pkl_path),
                    "available_perturbations": fit_out["available_perturbations"],
                    "split_counts": fit_out["split_counts"],
                    "pca_n_components": fit_out["pca_n_components"],
                    "val": fit_out["split_tables"]["val"],
                    "test": fit_out["split_tables"]["test"],
                }
            except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
                dropped_modalities[modality_name] = str(exc)
                log.warning("Skipping modality '%s': %s", modality_name, exc)

        if not modality_results:
            raise ValueError(
                "All configured modalities failed or had empty training overlap; nothing to fit."
            )
        if dropped_modalities:
            log.warning("[TabICL] Dropped modalities: %s", dropped_modalities)
        log.info("[TabICL] Completed modality fitting for %d modalities", len(modality_results))

        fused = {
            split_name: _fuse_uniform_split(
                per_modality=modality_results,
                split_name=split_name,
                gene_index=gene_index,
                gene_matrix=gene_matrix,
            )
            for split_name in ("val", "test")
        }
        log.info(
            "[TabICL] Fused predictions: val=%d test=%d",
            len(fused["val"]["perturbations"]),
            len(fused["test"]["perturbations"]),
        )
        train_split_labels = set(fold_splits["train"])
        _validate_eval_payload(
            split_name="val",
            split_payload=fused["val"],
            fold_split_labels=set(fold_splits["val"]),
            train_labels=train_split_labels,
            strict=self.strict_split_checks,
        )
        _validate_eval_payload(
            split_name="test",
            split_payload=fused["test"],
            fold_split_labels=set(fold_splits["test"]),
            train_labels=train_split_labels,
            strict=self.strict_split_checks,
        )

        dataset_name = str(getattr(datamodule, "dataset", "presage"))
        deg_cache_dir = self.degs_cache_dir or (logs_dir / "tabicl_multiview_degs")
        degs = compute_or_load_presage_degs(
            adata=adata,
            perturbation_key=self.perturbation_key,
            control_label=self.control_label,
            cache_dir=deg_cache_dir,
            top_n_genes=2000,
        )
        single_cells = adata.copy()
        single_cells.obs["gene"] = single_cells.obs[self.perturbation_key].astype(str)
        ctrl_cells = single_cells[single_cells.obs["gene"] == self.control_label].copy()
        train_splits = np.array(
            [p for p in fold_splits["train"] if p != self.control_label], dtype=object
        )
        aux_files = _resolve_eval_aux_files(
            presage_data_root=self.presage_data_root,
            dataset_name=dataset_name,
            seed=seed,
        )
        evaluator = PresageEvaluatorWrapper(
            var_names=gene_names,
            degs=degs,
            ctrl_cells=ctrl_cells,
            train_splits=train_splits,
            single_cells=single_cells,
            dataset=dataset_name,
            seed=seed,
            geneset_file=aux_files["geneset_file"],
            perturbation_cluster_file=aux_files["perturbation_cluster_file"],
            ncells_per_perturbation_file=aux_files["ncells_per_perturbation_file"],
        )
        log.info("[TabICL] Running PRESAGE-style evaluation on fused val/test predictions...")

        val_raw, val_summary = evaluator.evaluate_split(
            pert_keys=np.asarray(fused["val"]["perturbations"], dtype=object),
            tgts=np.asarray(fused["val"]["true_values"], dtype=np.float32),
            preds=np.asarray(fused["val"]["predictions"], dtype=np.float32),
            test=False,
        )
        test_raw, test_summary = evaluator.evaluate_split(
            pert_keys=np.asarray(fused["test"]["perturbations"], dtype=object),
            tgts=np.asarray(fused["test"]["true_values"], dtype=np.float32),
            preds=np.asarray(fused["test"]["predictions"], dtype=np.float32),
            test=True,
        )
        log.info("[TabICL] Validation summary metrics: %s", val_summary)
        log.info("[TabICL] Test summary metrics: %s", test_summary)

        val_log = {}
        val_log.update(self._build_metric_log_payload(prefix="val", metrics=val_summary))
        if self.log_raw_eval_metrics:
            val_log.update(self._build_metric_log_payload(prefix="val_raw", metrics=val_raw))
        test_log = {}
        test_log.update(self._build_metric_log_payload(prefix="test", metrics=test_summary))
        if self.log_raw_eval_metrics:
            test_log.update(self._build_metric_log_payload(prefix="test_raw", metrics=test_raw))
        if val_log:
            self._log_metrics(logger, val_log, step=0)
        if test_log:
            self._log_metrics(logger, test_log, step=0)

        val_metrics_path = logs_dir / "tabicl_multiview_val_metrics.json"
        test_metrics_path = logs_dir / "tabicl_multiview_test_metrics.json"
        val_metrics_path.write_text(
            json.dumps(
                _to_json_safe({"summary": val_summary, "raw": val_raw}),
                indent=2,
            ),
            encoding="utf-8",
        )
        test_metrics_path.write_text(
            json.dumps(
                _to_json_safe({"summary": test_summary, "raw": test_raw}),
                indent=2,
            ),
            encoding="utf-8",
        )

        if not self.log_raw_eval_metrics:
            val_raw = {k: float(v) for k, v in val_raw.items()}
            test_raw = {k: float(v) for k, v in test_raw.items()}

        artifact_path = output_dir / "tabicl_multiview_artifact.pkl"
        metadata = {
            "fold_id": fold_id,
            "split_json_path": str(split_json_path),
            "modality_pickle_paths": self.modality_pickle_paths,
            "dropped_modalities": dropped_modalities,
            "quantile_alphas": self.quantile_alphas,
            "n_genes": int(gene_matrix.shape[1]),
            "gene_names": gene_names,
            "fused_counts": {
                split: int(len(fused[split]["perturbations"]))
                for split in ("val", "test")
            },
        }
        payload = {
            "metadata": metadata,
            "modalities": modality_results,
            "fused": fused,
            "evaluation": {
                "val": {"summary": val_summary, "raw": val_raw},
                "test": {"summary": test_summary, "raw": test_raw},
            },
        }
        with artifact_path.open("wb") as f:
            pickle.dump(payload, f)
        log.info("[TabICL] Saved artifact to %s", artifact_path)

        self._last_run_payload = {
            "artifact_path": str(artifact_path),
            "val_metrics_path": str(val_metrics_path),
            "test_metrics_path": str(test_metrics_path),
            "val_summary": val_summary,
            "test_summary": test_summary,
        }
        if self.log_timing:
            total_elapsed = time.perf_counter() - fit_start
            log.info("[TabICL] Total fit elapsed %.1fs", total_elapsed)
        return {
            "artifact_path": str(artifact_path),
            "fold_id": fold_id,
            "presage_val_metrics": val_summary,
            "presage_test_metrics": test_summary,
            "presage_val_metrics_file": str(val_metrics_path),
            "presage_test_metrics_file": str(test_metrics_path),
        }

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
        del kwargs
        return {"output": x, "embedding": x}

    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        del kwargs
        return x

    def compute_loss(
        self, batch: dict[str, torch.Tensor], training: bool = True
    ) -> dict[str, torch.Tensor]:
        del training
        return {"loss": batch["loss"] if "loss" in batch else torch.tensor(0.0)}

    def save_checkpoint(self, dir_path: str | Path, overwrite: bool = True) -> None:
        dir_path = Path(dir_path)
        if dir_path.exists() and not overwrite:
            raise FileExistsError(f"Checkpoint path exists: {dir_path}")
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "model": "TabICLMultiviewModel",
            "last_run_payload": self._last_run_payload,
        }
        dir_path.write_text(json.dumps(_to_json_safe(state), indent=2), encoding="utf-8")

    def load_checkpoint(self, dir_path: str | Path, adata: ad.AnnData) -> None:
        del adata
        dir_path = Path(dir_path)
        if not dir_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {dir_path}")
        payload = json.loads(dir_path.read_text(encoding="utf-8"))
        self._last_run_payload = payload.get("last_run_payload")
