"""Multiview CatBoost model integrated with the train.py entrypoint."""

from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any, Mapping

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import torch
from catboost import CatBoostRegressor  # type: ignore[import-untyped]
from omegaconf import DictConfig, OmegaConf
from sklearn.decomposition import PCA  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from pfn_perturbation.evaluation import (
    compute_or_load_presage_degs,
)
from pfn_perturbation.models.base import BaseModel
from pfn_perturbation.models.transcriptomics.tabicl_multiview import (
    _build_coexpression_feature_map,
    _build_pickle_modality_table,
    _build_presage_evaluator,
    _build_rna_logfc_adata,
    _fuse_equal_weight_split,
    _fuse_stacking_split,
    _fuse_uncertainty_weighted_split,
    _learn_modality_uncertainty_calibration,
    _learn_stacking_weights,
    _normalize_labels,
    _split_labels_for_modality,
    _to_json_safe,
    _validate_eval_payload,
    _validate_split_disjointness,
)
from pfn_perturbation.utils import (
    load_split_json,
    normalize_perturbation_label,
    to_dense_float32,
)

log = logging.getLogger(__name__)

CATBOOST_DEFAULTS: dict[str, Any] = {
    "iterations": 1000,
    "learning_rate": None,
    "depth": 6,
    "l2_leaf_reg": 3.0,
    "random_seed": 42,
    "verbose": 0,
    "task_type": "CPU",
    "thread_count": -1,
}


class CatBoostMultiviewModel(BaseModel):
    """Multiview CatBoost model: one CatBoostRegressor(MultiRMSE) per modality.

    Follows the same pipeline as TabICLMultiviewModel:
    load modality pickle embeddings -> PCA -> fit regressor per modality ->
    fuse predictions across modalities -> PRESAGE evaluation.

    The regressor is CatBoost with ``loss_function='MultiRMSE'``, which
    predicts all Y PCA components in a single model per modality (much faster
    than fitting 128 independent models).
    """

    def __init__(
        self,
        modality: str = "transcriptomics",
        split_json_path: str | None = None,
        split_id: int = 0,
        control_label: str = "NTC",
        perturbation_key: str = "perturbation",
        batch_key: str | None = "Batch",
        x_pca_n_components: int = 128,
        y_pca_n_components: int = 128,
        scale_representation: bool = True,
        scale_genes: bool = True,
        concat_modality_features: bool = False,
        concat_impute_missing: bool = True,
        use_coexpression_embedding: bool = False,
        coexpression_source: str = "train_logfc",
        fusion_weighting_mode: str = "none",
        stacking_alpha: float = 1.0,
        uncertainty_weight_epsilon: float = 1e-8,
        modality_pickle_paths: Mapping[str, Any] | None = None,
        catboost_params: Mapping[str, Any] | DictConfig | None = None,
        presage_data_root: str
        | None = "/hpc/projects/icd.fast.ops/multpert/presage/data",
        degs_cache_dir: str | None = None,
        # train.py compatibility
        batch_size: int = 128,
        max_epochs: int = 1,
        accelerator: str = "auto",
        devices: str = "auto",
        log_raw_eval_metrics: bool = False,
        log_progress_every_components: int = 10,
        log_timing: bool = True,
        log_device_info: bool = True,
        strict_split_checks: bool = True,
        pct_train: float = 1.0,
        pct_train_seed: int = 42,
    ) -> None:
        super().__init__(modality=modality)
        self.split_json_path = (
            Path(str(split_json_path)) if split_json_path not in (None, "") else None
        )
        self.split_id = int(split_id)
        self.control_label = control_label
        self.perturbation_key = perturbation_key
        self.batch_key = str(batch_key) if batch_key not in (None, "", "None") else None
        self.x_pca_n_components = int(x_pca_n_components)
        self.y_pca_n_components = int(y_pca_n_components)
        self.scale_representation = bool(scale_representation)
        self.scale_genes = bool(scale_genes)
        self.concat_modality_features = bool(concat_modality_features)
        self.concat_impute_missing = bool(concat_impute_missing)
        self.use_coexpression_embedding = bool(use_coexpression_embedding)
        coexpression_source = str(coexpression_source).lower()
        if coexpression_source not in {"train_logfc", "ntc_controls"}:
            raise ValueError(
                "coexpression_source must be one of {'train_logfc', 'ntc_controls'}."
            )
        self.coexpression_source = coexpression_source
        fusion_weighting_mode = str(fusion_weighting_mode).lower()
        valid_modes = {
            "none",
            "global",
            "variance_modulated",
            "ridge_stacking",
            "lasso_stacking",
        }
        if fusion_weighting_mode not in valid_modes:
            raise ValueError(f"fusion_weighting_mode must be one of {valid_modes}.")
        self.fusion_weighting_mode = fusion_weighting_mode
        self.stacking_alpha = float(stacking_alpha)
        self.uncertainty_weight_epsilon = float(uncertainty_weight_epsilon)
        self.modality_pickle_paths = self._coerce_modality_mapping(
            modality_pickle_paths
        )
        self._catboost_config = self._coerce_catboost_config(catboost_params)
        self.presage_data_root = (
            Path(str(presage_data_root))
            if presage_data_root not in (None, "None", "")
            else None
        )
        self.degs_cache_dir = (
            Path(str(degs_cache_dir))
            if degs_cache_dir not in (None, "None", "")
            else None
        )
        # train.py compat
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.accelerator = accelerator
        self.devices = devices
        self.log_raw_eval_metrics = bool(log_raw_eval_metrics)
        self.log_progress_every_components = max(1, int(log_progress_every_components))
        self.log_timing = bool(log_timing)
        self.log_device_info = bool(log_device_info)
        self.strict_split_checks = bool(strict_split_checks)
        self.pct_train = float(pct_train)
        self.pct_train_seed = int(pct_train_seed)
        self._last_run_payload: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Config coercion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_modality_mapping(
        mapping: Mapping[str, Any] | DictConfig | None,
    ) -> dict[str, str]:
        if mapping is None:
            return {}
        if isinstance(mapping, DictConfig):
            resolved = OmegaConf.to_container(mapping, resolve=True)
        else:
            resolved = dict(mapping)
        if not isinstance(resolved, dict):
            raise TypeError("modality_pickle_paths must resolve to a mapping.")
        return {str(k): str(v) for k, v in resolved.items()}

    @staticmethod
    def _coerce_catboost_config(
        config: Mapping[str, Any] | DictConfig | None,
    ) -> dict[str, Any]:
        if config is None:
            resolved: dict[str, Any] = {}
        elif isinstance(config, DictConfig):
            container = OmegaConf.to_container(config, resolve=True)
            if not isinstance(container, dict):
                raise TypeError("catboost_params must resolve to a mapping.")
            resolved = dict(container)
        else:
            resolved = dict(config)
        return {**CATBOOST_DEFAULTS, **resolved}

    def _catboost_kwargs(self) -> dict[str, Any]:
        """Build kwargs dict for CatBoostRegressor constructor."""
        kw = dict(self._catboost_config)
        kw["loss_function"] = "MultiRMSE"
        # Remove None values so CatBoost uses its own defaults
        return {k: v for k, v in kw.items() if v is not None}

    # ------------------------------------------------------------------
    # Logging helpers (same as TabICLMultiviewModel)
    # ------------------------------------------------------------------

    def _prepare_adata_from_datamodule(self, datamodule: Any) -> ad.AnnData:
        if getattr(datamodule, "adata_rna", None) is not None:
            adata = datamodule.adata_rna.copy()
        elif getattr(datamodule, "data_file_path", None):
            path = Path(str(datamodule.data_file_path))
            adata = (
                ad.read_zarr(path)
                if path.is_dir() or path.suffix == ".zarr"
                else ad.read_h5ad(path)
            )
        else:
            raise ValueError(
                "Datamodule must expose `adata_rna` or `data_file_path` for CatBoost multiview."
            )
        perturbation_col = getattr(
            datamodule, "perturbation_col", self.perturbation_key
        )
        if perturbation_col not in adata.obs:
            raise KeyError(
                f"Missing perturbation column '{perturbation_col}' in AnnData."
            )
        adata.obs[self.perturbation_key] = (
            adata.obs[perturbation_col]
            .astype(str)
            .map(lambda x: normalize_perturbation_label(x, self.control_label))
        )
        if self.control_label not in set(
            adata.obs[self.perturbation_key].astype(str).tolist()
        ):
            raise ValueError(
                f"Control label '{self.control_label}' missing in provided AnnData."
            )
        return adata

    def _extract_ntc_matrix(self, adata: ad.AnnData) -> np.ndarray:
        """Return NTC (control) rows as a dense (n_ntc, n_genes) matrix."""
        pert_col = adata.obs[self.perturbation_key].astype(str)
        mask = (pert_col == self.control_label).to_numpy()
        if not mask.any():
            raise ValueError(
                f"coexpression_source='ntc_controls' requires control rows "
                f"labeled '{self.control_label}' in AnnData."
            )
        return to_dense_float32(adata[mask].X)

    # ------------------------------------------------------------------
    # Per-modality fitting: CatBoost with MultiRMSE
    # ------------------------------------------------------------------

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
            "[CatBoost][%s] overlap counts: train=%d val=%d test=%d (available=%d)",
            modality_name,
            len(split_labels["train"]),
            len(split_labels["val"]),
            len(split_labels["test"]),
            len(available),
        )
        train_labels = split_labels["train"]
        if self.pct_train < 1.0:
            rng = np.random.RandomState(self.pct_train_seed)
            n_keep = max(1, int(len(train_labels) * self.pct_train))
            train_labels = sorted(rng.choice(train_labels, size=n_keep, replace=False))
            log.info(
                "[CatBoost][%s] pct_train=%.2f: subsampled %d -> %d train perturbations",
                modality_name,
                self.pct_train,
                len(split_labels["train"]),
                len(train_labels),
            )
        if not train_labels:
            raise ValueError("No train perturbations available for this modality.")

        # -- Stack training data --
        x_train = np.vstack([feature_map[p] for p in train_labels]).astype(np.float32)
        y_train = np.vstack([gene_matrix[gene_index[p]] for p in train_labels]).astype(
            np.float32
        )

        max_valid_x = min(x_train.shape[0], x_train.shape[1])
        max_valid_y = min(y_train.shape[0], y_train.shape[1])
        if max_valid_x <= 1 or max_valid_y <= 1:
            raise ValueError("Insufficient train samples/features for PCA + CatBoost.")
        x_effective_components = min(int(self.x_pca_n_components), int(max_valid_x))
        y_effective_components = min(int(self.y_pca_n_components), int(max_valid_y))
        x_padding_applied = x_effective_components < int(self.x_pca_n_components)
        log.info(
            "[CatBoost][%s] feature_dim=%d train_n=%d x_pca(requested=%d,effective=%d,padded=%s) y_pca(requested=%d,effective=%d)",
            modality_name,
            x_train.shape[1],
            x_train.shape[0],
            int(self.x_pca_n_components),
            x_effective_components,
            x_padding_applied,
            int(self.y_pca_n_components),
            y_effective_components,
        )

        # -- Scaling + PCA --
        rep_scaler = StandardScaler() if self.scale_representation else None
        gene_scaler = StandardScaler() if self.scale_genes else None

        x_train_scaled = (
            rep_scaler.fit_transform(x_train) if rep_scaler is not None else x_train
        )
        y_train_scaled = (
            gene_scaler.fit_transform(y_train) if gene_scaler is not None else y_train
        )

        rep_pca = PCA(n_components=x_effective_components)
        gene_pca = PCA(n_components=y_effective_components)
        x_train_pca_raw = rep_pca.fit_transform(x_train_scaled)
        y_train_pca = gene_pca.fit_transform(y_train_scaled)
        x_requested_components = int(self.x_pca_n_components)

        def _pad_x_pca(x_pca: np.ndarray) -> np.ndarray:
            if x_pca.shape[1] == x_requested_components:
                return x_pca.astype(np.float32)
            if x_pca.shape[1] > x_requested_components:
                return x_pca[:, :x_requested_components].astype(np.float32)
            return np.pad(
                x_pca,
                ((0, 0), (0, x_requested_components - x_pca.shape[1])),
                mode="constant",
                constant_values=0.0,
            ).astype(np.float32)

        x_train_pca = _pad_x_pca(x_train_pca_raw)

        # -- Prepare val/test query data --
        split_tables: dict[str, dict[str, Any]] = {}
        query_data: dict[str, dict[str, Any]] = {}
        for split_name in ("val", "test"):
            labels = split_labels[split_name]
            if not labels:
                split_tables[split_name] = {
                    "perturbations": [],
                    "predictions": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                    "mean_predictions": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                    "variance_predictions": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                    "true_values": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                    "mean_pca": np.zeros((0, y_effective_components), dtype=np.float32),
                    "variance_pca": np.zeros(
                        (0, y_effective_components), dtype=np.float32
                    ),
                    "true_pca": np.zeros((0, y_effective_components), dtype=np.float32),
                }
                continue

            x_query = np.vstack([feature_map[p] for p in labels]).astype(np.float32)
            y_true = np.vstack([gene_matrix[gene_index[p]] for p in labels]).astype(
                np.float32
            )
            x_query_scaled = (
                rep_scaler.transform(x_query) if rep_scaler is not None else x_query
            )
            x_query_pca = _pad_x_pca(rep_pca.transform(x_query_scaled))
            y_true_scaled = (
                gene_scaler.transform(y_true) if gene_scaler is not None else y_true
            )
            y_true_pca = gene_pca.transform(y_true_scaled).astype(np.float32)
            query_data[split_name] = {
                "labels": labels,
                "y_true": y_true,
                "y_true_pca": y_true_pca,
                "x_query_pca": x_query_pca,
            }

        # -- Fit CatBoost (single model, all PCA components at once) --
        cb = CatBoostRegressor(**self._catboost_kwargs())
        cb.fit(x_train_pca, y_train_pca)
        log.info(
            "[CatBoost][%s] model fitted: %d iterations, %d targets",
            modality_name,
            cb.tree_count_,
            y_effective_components,
        )

        # -- Predict on val/test --
        for split_name, qd in query_data.items():
            mean_pca = np.asarray(cb.predict(qd["x_query_pca"]), dtype=np.float32)
            if mean_pca.ndim == 1:
                mean_pca = mean_pca.reshape(-1, 1)
            variance_pca = np.zeros_like(mean_pca)

            # Inverse PCA to gene space
            mean_gene_scaled = gene_pca.inverse_transform(mean_pca)
            mean_gene = (
                gene_scaler.inverse_transform(mean_gene_scaled)
                if gene_scaler is not None
                else mean_gene_scaled
            )
            # Variance is zero in PCA space, so zero in gene space too
            variance_gene = np.zeros_like(mean_gene)

            split_tables[split_name] = {
                "perturbations": qd["labels"],
                "predictions": mean_gene.astype(np.float32),
                "mean_predictions": mean_gene.astype(np.float32),
                "variance_predictions": variance_gene.astype(np.float32),
                "true_values": qd["y_true"].astype(np.float32),
                "mean_pca": mean_pca.astype(np.float32),
                "variance_pca": variance_pca.astype(np.float32),
                "true_pca": qd["y_true_pca"].astype(np.float32),
            }
            log.info(
                "[CatBoost][%s][%s] complete: n_perturbations=%d",
                modality_name,
                split_name,
                len(qd["labels"]),
            )

        elapsed = time.perf_counter() - modality_start
        if self.log_timing:
            log.info("[CatBoost][%s] modality elapsed %.1fs", modality_name, elapsed)

        return {
            "available_perturbations": sorted(available),
            "split_tables": split_tables,
            "split_counts": {k: len(v) for k, v in split_labels.items()},
            "x_pca_requested_components": int(self.x_pca_n_components),
            "x_pca_effective_components": int(x_effective_components),
            "x_pca_padding_applied": bool(x_padding_applied),
            "y_pca_requested_components": int(self.y_pca_n_components),
            "y_pca_effective_components": int(y_effective_components),
            "gene_pca": gene_pca,
            "gene_scaler": gene_scaler,
        }

    # ------------------------------------------------------------------
    # Concatenated mode
    # ------------------------------------------------------------------

    def _fit_concatenated(
        self,
        feature_maps: dict[str, dict[str, np.ndarray]],
        fold_splits: dict[str, list[str]],
        gene_index: dict[str, int],
        gene_matrix: np.ndarray,
    ) -> dict[str, dict[str, Any]]:
        """Fit with concatenated per-modality features (single CatBoost MultiRMSE)."""
        concat_start = time.perf_counter()
        # Build per-modality availability and union/intersection
        per_mod_avail: dict[str, set[str]] = {}
        any_avail: set[str] = set()
        all_avail: set[str] | None = None
        for mod_name, fm in feature_maps.items():
            mod_perts = set(fm.keys()) & set(gene_index.keys())
            per_mod_avail[mod_name] = mod_perts
            any_avail |= mod_perts
            all_avail = mod_perts if all_avail is None else all_avail & mod_perts

        usable = any_avail if self.concat_impute_missing else (all_avail or set())
        if not usable:
            raise ValueError("No perturbations found in modalities.")

        split_labels: dict[str, list[str]] = {}
        for sn in ("train", "val", "test"):
            normalized = _normalize_labels(list(fold_splits[sn]), self.control_label)
            split_labels[sn] = sorted(set(normalized) & usable)

        train_labels = split_labels["train"]
        if self.pct_train < 1.0:
            rng = np.random.RandomState(self.pct_train_seed)
            n_keep = max(1, int(len(train_labels) * self.pct_train))
            train_labels = sorted(rng.choice(train_labels, size=n_keep, replace=False))
        if not train_labels:
            raise ValueError("No train perturbations for concat mode.")
        log.info(
            "[CatBoost][concat] perturbations: train=%d val=%d test=%d",
            len(train_labels),
            len(split_labels["val"]),
            len(split_labels["test"]),
        )

        # Y preparation
        y_train = np.vstack([gene_matrix[gene_index[p]] for p in train_labels]).astype(
            np.float32
        )
        gene_scaler = StandardScaler() if self.scale_genes else None
        y_train_scaled = (
            gene_scaler.fit_transform(y_train) if gene_scaler is not None else y_train
        )

        # Per-modality X decomposition + concatenation with imputation
        mod_names = sorted(feature_maps.keys())
        modality_decomps: dict[str, tuple[Any, Any, int]] = {}  # (pca, scaler, rank)
        x_train_parts: list[np.ndarray] = []

        for mod_name in mod_names:
            fm = feature_maps[mod_name]
            avail = per_mod_avail[mod_name]
            avail_train = [p for p in train_labels if p in avail]
            x_mod_fit = np.vstack([fm[p] for p in avail_train]).astype(np.float32)
            scaler = StandardScaler() if self.scale_representation else None
            x_scaled = (
                scaler.fit_transform(x_mod_fit) if scaler is not None else x_mod_fit
            )
            rank = min(self.x_pca_n_components, x_scaled.shape[0], x_scaled.shape[1])
            decomp = PCA(n_components=rank)
            x_decomposed = decomp.fit_transform(x_scaled).astype(np.float32)
            # Build full train matrix — zero-fill for missing (= mean in PCA space)
            avail_set = set(avail_train)
            x_train_mod = np.zeros((len(train_labels), rank), dtype=np.float32)
            decomp_idx = 0
            for row_idx, p in enumerate(train_labels):
                if p in avail_set:
                    x_train_mod[row_idx] = x_decomposed[decomp_idx]
                    decomp_idx += 1
            n_imputed = len(train_labels) - len(avail_train)
            x_train_parts.append(x_train_mod)
            modality_decomps[mod_name] = (decomp, scaler, rank)
            log.info(
                "[CatBoost][concat] %s: feature_dim=%d -> rank=%d, imputed=%d/%d",
                mod_name,
                x_mod_fit.shape[1],
                rank,
                n_imputed,
                len(train_labels),
            )

        x_train_concat = np.hstack(x_train_parts).astype(np.float32)
        log.info(
            "[CatBoost][concat] total X dim: %d (from %d modalities)",
            x_train_concat.shape[1],
            len(mod_names),
        )

        # Y PCA
        y_eff = min(
            self.y_pca_n_components, y_train_scaled.shape[0], y_train_scaled.shape[1]
        )
        gene_pca = PCA(n_components=y_eff)
        y_train_pca = gene_pca.fit_transform(y_train_scaled).astype(np.float32)

        # Fit CatBoost (single model, all PCA components)
        cb = CatBoostRegressor(**self._catboost_kwargs())
        cb.fit(x_train_concat, y_train_pca)
        log.info(
            "[CatBoost][concat] model fitted: %d iterations, %d targets",
            cb.tree_count_,
            y_eff,
        )

        # Predict on val/test
        result: dict[str, dict[str, Any]] = {}
        for split_name in ("val", "test"):
            labels = split_labels[split_name]
            if not labels:
                result[split_name] = {
                    "perturbations": [],
                    "predictions": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                    "mean_predictions": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                    "variance_predictions": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                    "true_values": np.zeros(
                        (0, gene_matrix.shape[1]), dtype=np.float32
                    ),
                }
                continue
            # Build query X with imputation
            x_parts: list[np.ndarray] = []
            for mod_name in mod_names:
                fm = feature_maps[mod_name]
                decomp_m, scaler_m, rank_m = modality_decomps[mod_name]
                avail = per_mod_avail[mod_name]
                avail_labels = [p for p in labels if p in avail]
                if avail_labels:
                    x_mod = np.vstack([fm[p] for p in avail_labels]).astype(np.float32)
                    x_sc = scaler_m.transform(x_mod) if scaler_m is not None else x_mod
                    x_dec = decomp_m.transform(x_sc).astype(np.float32)
                    avail_set = set(avail_labels)
                    x_mod_full = np.zeros((len(labels), rank_m), dtype=np.float32)
                    decomp_idx = 0
                    for row_idx, p in enumerate(labels):
                        if p in avail_set:
                            x_mod_full[row_idx] = x_dec[decomp_idx]
                            decomp_idx += 1
                    x_parts.append(x_mod_full)
                else:
                    x_parts.append(np.zeros((len(labels), rank_m), dtype=np.float32))
            x_concat = np.hstack(x_parts).astype(np.float32)

            # Predict and inverse-transform
            mean_pca = np.asarray(cb.predict(x_concat), dtype=np.float32)
            if mean_pca.ndim == 1:
                mean_pca = mean_pca.reshape(-1, 1)
            mean_gene_scaled = gene_pca.inverse_transform(mean_pca)
            mean_gene = (
                gene_scaler.inverse_transform(mean_gene_scaled)
                if gene_scaler is not None
                else mean_gene_scaled
            ).astype(np.float32)
            y_true = np.vstack([gene_matrix[gene_index[p]] for p in labels]).astype(
                np.float32
            )
            result[split_name] = {
                "perturbations": labels,
                "predictions": mean_gene,
                "mean_predictions": mean_gene,
                "variance_predictions": np.zeros_like(mean_gene),
                "true_values": y_true,
            }
            log.info(
                "[CatBoost][concat][%s] complete: n_perturbations=%d",
                split_name,
                len(labels),
            )

        elapsed = time.perf_counter() - concat_start
        if self.log_timing:
            log.info("[CatBoost][concat] elapsed %.1fs", elapsed)
        return result

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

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
        """Fit the CatBoost multiview model and write artifacts to ``output_dir``."""
        del data_path, perturbation_key, context_key, train_ratio, val_ratio, test_ratio
        del n_cells, counts_layer, max_epochs, accelerator, devices
        del save_representations
        fit_start = time.perf_counter()
        if not self.modality_pickle_paths:
            raise ValueError(
                "modality_pickle_paths must contain at least one modality."
            )
        if datamodule is None:
            raise ValueError("CatBoostMultiviewModel requires an external datamodule.")
        if hasattr(datamodule, "setup"):
            log.info("[CatBoost] Running datamodule.setup()...")
            datamodule.setup()

        fold_id = int(getattr(datamodule, "split_id", self.split_id))
        split_json_path_raw = getattr(
            datamodule, "split_json_path", str(self.split_json_path)
        )
        split_json_path = Path(str(split_json_path_raw))
        if not split_json_path.exists():
            raise FileNotFoundError(f"Split JSON not found: {split_json_path}")
        fold_splits = load_split_json(split_json_path=split_json_path, split_id=fold_id)
        fold_splits = {
            k: _normalize_labels(v, self.control_label) for k, v in fold_splits.items()
        }
        _validate_split_disjointness(
            fold_splits=fold_splits,
            strict=self.strict_split_checks,
        )
        log.info(
            "[CatBoost] Starting fit: fold=%d, modalities=%d, x_pca=%d, y_pca=%d, batch_key=%s, fusion=%s",
            fold_id,
            len(self.modality_pickle_paths),
            self.x_pca_n_components,
            self.y_pca_n_components,
            self.batch_key,
            self.fusion_weighting_mode,
        )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        adata = self._prepare_adata_from_datamodule(datamodule=datamodule)
        log.info(
            "[CatBoost] Loaded AnnData: n_obs=%d n_vars=%d", adata.n_obs, adata.n_vars
        )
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
            "[CatBoost] Built RNA logFC table: n_perturbations=%d n_genes=%d",
            gene_matrix.shape[0],
            gene_matrix.shape[1],
        )

        # -- Load all modality feature maps --
        modality_results: dict[str, dict[str, Any]] = {}
        dropped_modalities: dict[str, str] = {}

        if self.concat_modality_features:
            log.info("[CatBoost] Using concatenated modality features mode")
            feature_maps: dict[str, dict[str, np.ndarray]] = {}
            for modality_name, pkl_path in self.modality_pickle_paths.items():
                try:
                    feature_maps[modality_name] = _build_pickle_modality_table(
                        pkl_path=pkl_path,
                        control_label=self.control_label,
                    )
                except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
                    dropped_modalities[modality_name] = str(exc)
                    log.warning("Skipping modality '%s': %s", modality_name, exc)
            if not feature_maps:
                raise ValueError("All modalities failed to load in concat mode.")
            if self.use_coexpression_embedding:
                target_gene_col = (
                    adata_logfc.obs["target_gene"].astype(str).to_numpy()
                    if "target_gene" in adata_logfc.obs.columns
                    else None
                )
                ntc_matrix = (
                    self._extract_ntc_matrix(adata)
                    if self.coexpression_source == "ntc_controls"
                    else None
                )
                feature_maps["gex_coexpression"] = _build_coexpression_feature_map(
                    gene_matrix=gene_matrix,
                    gene_names=gene_names,
                    pert_labels=pert_labels,
                    gene_index=gene_index,
                    fold_splits=fold_splits,
                    control_label=self.control_label,
                    n_components=self.x_pca_n_components,
                    target_gene_col=target_gene_col,
                    ntc_matrix=ntc_matrix,
                )
            fused = self._fit_concatenated(
                feature_maps=feature_maps,
                fold_splits=fold_splits,
                gene_index=gene_index,
                gene_matrix=gene_matrix,
            )
            modality_weights: dict[str, dict[str, float]] = {}
            stacking_weights: np.ndarray | None = None
            stacking_modality_order: list[str] | None = None

        for modality_name, pkl_path in self.modality_pickle_paths.items():
            if self.concat_modality_features:
                continue
            log.info(
                "[CatBoost] Starting modality '%s' from %s", modality_name, pkl_path
            )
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
                    "x_pca_requested_components": fit_out["x_pca_requested_components"],
                    "x_pca_effective_components": fit_out["x_pca_effective_components"],
                    "x_pca_padding_applied": fit_out["x_pca_padding_applied"],
                    "y_pca_requested_components": fit_out["y_pca_requested_components"],
                    "y_pca_effective_components": fit_out["y_pca_effective_components"],
                    "val": fit_out["split_tables"]["val"],
                    "test": fit_out["split_tables"]["test"],
                    "gene_pca": fit_out["gene_pca"],
                    "gene_scaler": fit_out["gene_scaler"],
                }
            except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
                dropped_modalities[modality_name] = str(exc)
                log.warning("Skipping modality '%s': %s", modality_name, exc)

        if not self.concat_modality_features and not modality_results:
            raise ValueError(
                "All configured modalities failed or had empty training overlap; nothing to fit."
            )
        if dropped_modalities:
            log.warning("[CatBoost] Dropped modalities: %s", dropped_modalities)
        if not self.concat_modality_features:
            log.info(
                "[CatBoost] Completed modality fitting for %d modalities",
                len(modality_results),
            )

        # -- Fusion (skip in concat mode) --
        if self.concat_modality_features:
            pass  # fused, modality_weights, stacking_* already set above
        elif self.fusion_weighting_mode == "none":
            modality_weights = {}
            fused = {
                split_name: _fuse_equal_weight_split(
                    per_modality=modality_results,
                    split_name=split_name,
                    gene_index=gene_index,
                    gene_matrix=gene_matrix,
                    prediction_key="mean_predictions",
                )
                for split_name in ("val", "test")
            }
        elif self.fusion_weighting_mode in {"ridge_stacking", "lasso_stacking"}:
            method = (
                "ridge" if self.fusion_weighting_mode == "ridge_stacking" else "lasso"
            )
            stacking_weights, stacking_modality_order = _learn_stacking_weights(
                per_modality=modality_results,
                split_name="val",
                alpha=self.stacking_alpha,
                method=method,
            )
            modality_weights = {
                m: {"stacking_weight": float(stacking_weights[i])}
                for i, m in enumerate(stacking_modality_order)
            }
            fused = {
                split_name: _fuse_stacking_split(
                    per_modality=modality_results,
                    split_name=split_name,
                    gene_index=gene_index,
                    gene_matrix=gene_matrix,
                    weights=stacking_weights,
                    modality_order=stacking_modality_order,
                )
                for split_name in ("val", "test")
            }
        else:
            # global / variance_modulated
            modality_weights = _learn_modality_uncertainty_calibration(
                per_modality=modality_results,
                prediction_key="mean_predictions",
                epsilon=self.uncertainty_weight_epsilon,
            )
            fused = {
                split_name: _fuse_uncertainty_weighted_split(
                    per_modality=modality_results,
                    split_name=split_name,
                    gene_index=gene_index,
                    gene_matrix=gene_matrix,
                    prediction_key="mean_predictions",
                    calibration=modality_weights,
                    epsilon=self.uncertainty_weight_epsilon,
                    weighting_mode=self.fusion_weighting_mode,
                )
                for split_name in ("val", "test")
            }
        log.info(
            "[CatBoost] Fused predictions: val=%d test=%d",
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

        # -- PRESAGE evaluation --
        dataset_name = str(getattr(datamodule, "dataset", "presage"))
        deg_cache_dir = self.degs_cache_dir or (logs_dir / "catboost_multiview_degs")
        degs = compute_or_load_presage_degs(
            adata=adata,
            perturbation_key=self.perturbation_key,
            control_label=self.control_label,
            cache_dir=deg_cache_dir,
            top_n_genes=2000,
        )
        evaluator, _train_eval_keys, _train_eval_tgts = _build_presage_evaluator(
            adata=adata,
            perturbation_key=self.perturbation_key,
            control_label=self.control_label,
            gene_names=gene_names,
            fold_splits=fold_splits,
            gene_index=gene_index,
            gene_matrix=gene_matrix,
            degs=degs,
            presage_data_root=self.presage_data_root,
            dataset_name=dataset_name,
            seed=seed,
        )
        log.info(
            "[CatBoost] Running PRESAGE-style evaluation "
            "on fused val/test predictions..."
        )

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
            train_pert_keys=_train_eval_keys,
            train_tgts=_train_eval_tgts,
        )
        log.info("[CatBoost] Fused validation summary metrics: %s", val_summary)
        log.info("[CatBoost] Fused test summary metrics: %s", test_summary)

        # -- Per-modality PRESAGE evaluation --
        eval_out_per_modality: dict[
            str, dict[str, dict[str, float | None] | dict[str, float]]
        ] = {}
        for modality_name, modality_result in modality_results.items():
            mod_val = modality_result["val"]
            mod_test = modality_result["test"]
            val_perts = np.asarray(mod_val["perturbations"], dtype=object)
            test_perts = np.asarray(mod_test["perturbations"], dtype=object)
            if val_perts.size == 0 and test_perts.size == 0:
                log.warning(
                    "[CatBoost] Skipping per-modality evaluation for '%s': no perturbations",
                    modality_name,
                )
                continue
            try:
                mod_eval: dict[str, dict[str, float | None] | dict[str, float]] = {}
                if val_perts.size > 0:
                    mod_val_raw, mod_val_summary = evaluator.evaluate_split(
                        pert_keys=val_perts,
                        tgts=np.asarray(mod_val["true_values"], dtype=np.float32),
                        preds=np.asarray(mod_val["mean_predictions"], dtype=np.float32),
                        test=False,
                    )
                    mod_eval["val_raw"] = mod_val_raw
                    mod_eval["val_summary"] = mod_val_summary
                else:
                    mod_eval["val_raw"] = {}
                    mod_eval["val_summary"] = {}
                if test_perts.size > 0:
                    mod_test_raw, mod_test_summary = evaluator.evaluate_split(
                        pert_keys=test_perts,
                        tgts=np.asarray(mod_test["true_values"], dtype=np.float32),
                        preds=np.asarray(
                            mod_test["mean_predictions"], dtype=np.float32
                        ),
                        test=True,
                        train_pert_keys=_train_eval_keys,
                        train_tgts=_train_eval_tgts,
                    )
                    mod_eval["test_raw"] = mod_test_raw
                    mod_eval["test_summary"] = mod_test_summary
                else:
                    mod_eval["test_raw"] = {}
                    mod_eval["test_summary"] = {}
                eval_out_per_modality[modality_name] = mod_eval
                log.info(
                    "[CatBoost] Per-modality '%s' val summary: %s",
                    modality_name,
                    mod_eval["val_summary"],
                )
                log.info(
                    "[CatBoost] Per-modality '%s' test summary: %s",
                    modality_name,
                    mod_eval["test_summary"],
                )
            except Exception as exc:
                log.warning(
                    "[CatBoost] Per-modality evaluation failed for '%s': %s",
                    modality_name,
                    exc,
                )

        # -- Logger payloads --
        val_log: dict[str, float] = {}
        val_log.update(
            self._build_metric_log_payload(prefix="val", metrics=val_summary)
        )
        if self.log_raw_eval_metrics:
            val_log.update(
                self._build_metric_log_payload(prefix="val_raw", metrics=val_raw)
            )
        for mod_name, mod_eval in eval_out_per_modality.items():
            mod_key = self._sanitize_metric_key(mod_name)
            val_log.update(
                self._build_metric_log_payload(
                    prefix=f"val_modality_{mod_key}",
                    metrics=mod_eval.get("val_summary", {}),
                )
            )
            if self.log_raw_eval_metrics:
                val_log.update(
                    self._build_metric_log_payload(
                        prefix=f"val_modality_{mod_key}_raw",
                        metrics=mod_eval.get("val_raw", {}),
                    )
                )

        test_log: dict[str, float] = {}
        test_log.update(
            self._build_metric_log_payload(prefix="test", metrics=test_summary)
        )
        if self.log_raw_eval_metrics:
            test_log.update(
                self._build_metric_log_payload(prefix="test_raw", metrics=test_raw)
            )
        for mod_name, mod_eval in eval_out_per_modality.items():
            mod_key = self._sanitize_metric_key(mod_name)
            test_log.update(
                self._build_metric_log_payload(
                    prefix=f"test_modality_{mod_key}",
                    metrics=mod_eval.get("test_summary", {}),
                )
            )
            if self.log_raw_eval_metrics:
                test_log.update(
                    self._build_metric_log_payload(
                        prefix=f"test_modality_{mod_key}_raw",
                        metrics=mod_eval.get("test_raw", {}),
                    )
                )

        weight_log: dict[str, float] = {}
        for modality_name, modality_stats in modality_weights.items():
            metric_key = self._sanitize_metric_key(modality_name)
            weight_val = modality_stats.get("rank_weight") or modality_stats.get(
                "stacking_weight"
            )
            if isinstance(weight_val, (int, float)):
                weight_log[f"weights/{metric_key}"] = float(weight_val)
        if val_log:
            self._log_metrics(logger, val_log, step=0)
        if test_log:
            self._log_metrics(logger, test_log, step=0)
        if weight_log:
            self._log_metrics(logger, weight_log, step=0)

        # -- Write JSON metric files --
        val_metrics_path = logs_dir / "catboost_multiview_val_metrics.json"
        test_metrics_path = logs_dir / "catboost_multiview_test_metrics.json"
        weights_path: Path | None = None
        val_metrics_path.write_text(
            json.dumps(
                _to_json_safe(
                    {
                        "summary": val_summary,
                        "raw": val_raw,
                        "per_modality": {
                            mod_name: {
                                "summary": mod_eval.get("val_summary", {}),
                                "raw": mod_eval.get("val_raw", {}),
                            }
                            for mod_name, mod_eval in eval_out_per_modality.items()
                        },
                    }
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        test_metrics_path.write_text(
            json.dumps(
                _to_json_safe(
                    {
                        "summary": test_summary,
                        "raw": test_raw,
                        "per_modality": {
                            mod_name: {
                                "summary": mod_eval.get("test_summary", {}),
                                "raw": mod_eval.get("test_raw", {}),
                            }
                            for mod_name, mod_eval in eval_out_per_modality.items()
                        },
                    }
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        if self.fusion_weighting_mode != "none":
            weights_path = logs_dir / "catboost_multiview_modality_weights.json"
            weights_content: dict[str, Any] = {
                "fusion_weighting_mode": self.fusion_weighting_mode,
                "weights": modality_weights,
            }
            if self.fusion_weighting_mode in {"ridge_stacking", "lasso_stacking"}:
                weights_content["stacking_alpha"] = self.stacking_alpha
                if stacking_weights is not None:
                    weights_content["stacking_weights_array"] = (
                        stacking_weights.tolist()
                    )
                if stacking_modality_order is not None:
                    weights_content["stacking_modality_order"] = stacking_modality_order
            else:
                weights_content["uncertainty_weight_epsilon"] = (
                    self.uncertainty_weight_epsilon
                )
            weights_path.write_text(
                json.dumps(_to_json_safe(weights_content), indent=2),
                encoding="utf-8",
            )

        if not self.log_raw_eval_metrics:
            val_raw = {k: float(v) for k, v in val_raw.items()}
            test_raw = {k: float(v) for k, v in test_raw.items()}

        # -- Save pickle artifact --
        artifact_path = output_dir / "catboost_multiview_artifact.pkl"
        metadata: dict[str, Any] = {
            "fold_id": fold_id,
            "split_json_path": str(split_json_path),
            "modality_pickle_paths": self.modality_pickle_paths,
            "dropped_modalities": dropped_modalities,
            "fusion_weighting_mode": self.fusion_weighting_mode,
            "x_pca_n_components": int(self.x_pca_n_components),
            "y_pca_n_components": int(self.y_pca_n_components),
            "n_genes": int(gene_matrix.shape[1]),
            "gene_names": gene_names,
            "fused_counts": {
                split: len(fused[split]["perturbations"]) for split in ("val", "test")
            },
            "catboost_params": self._catboost_config,
        }
        if self.fusion_weighting_mode in {"ridge_stacking", "lasso_stacking"}:
            metadata["stacking_alpha"] = self.stacking_alpha
        else:
            metadata["uncertainty_weight_epsilon"] = self.uncertainty_weight_epsilon
        payload: dict[str, Any] = {
            "metadata": metadata,
            "modalities": modality_results,
            "fused": fused,
            "modality_weights": modality_weights,
            "evaluation": {
                "val": {"summary": val_summary, "raw": val_raw},
                "test": {"summary": test_summary, "raw": test_raw},
            },
            "per_modality_evaluation": {
                mod_name: {
                    "val": {
                        "summary": mod_eval.get("val_summary", {}),
                        "raw": mod_eval.get("val_raw", {}),
                    },
                    "test": {
                        "summary": mod_eval.get("test_summary", {}),
                        "raw": mod_eval.get("test_raw", {}),
                    },
                }
                for mod_name, mod_eval in eval_out_per_modality.items()
            },
        }
        with artifact_path.open("wb") as f:
            pickle.dump(payload, f)
        log.info("[CatBoost] Saved artifact to %s", artifact_path)

        self._last_run_payload = {
            "artifact_path": str(artifact_path),
            "val_metrics_path": str(val_metrics_path),
            "test_metrics_path": str(test_metrics_path),
            "weights_path": str(weights_path) if weights_path is not None else None,
            "fusion_weighting_mode": self.fusion_weighting_mode,
            "val_summary": val_summary,
            "test_summary": test_summary,
            "per_modality_val_summary": {
                mod_name: mod_eval.get("val_summary", {})
                for mod_name, mod_eval in eval_out_per_modality.items()
            },
            "per_modality_test_summary": {
                mod_name: mod_eval.get("test_summary", {})
                for mod_name, mod_eval in eval_out_per_modality.items()
            },
        }
        if self.log_timing:
            total_elapsed = time.perf_counter() - fit_start
            log.info("[CatBoost] Total fit elapsed %.1fs", total_elapsed)
        return {
            "artifact_path": str(artifact_path),
            "fold_id": fold_id,
            "presage_val_metrics": val_summary,
            "presage_test_metrics": test_summary,
            "presage_val_metrics_file": str(val_metrics_path),
            "presage_test_metrics_file": str(test_metrics_path),
            "catboost_weights_file": str(weights_path)
            if weights_path is not None
            else None,
            "fusion_weighting_mode": self.fusion_weighting_mode,
            "per_modality_presage_val_metrics": {
                mod_name: mod_eval.get("val_summary", {})
                for mod_name, mod_eval in eval_out_per_modality.items()
            },
            "per_modality_presage_test_metrics": {
                mod_name: mod_eval.get("test_summary", {})
                for mod_name, mod_eval in eval_out_per_modality.items()
            },
        }

    # ------------------------------------------------------------------
    # BaseModel stubs
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Return the input unchanged as both output and embedding."""
        del kwargs
        return {"output": x, "embedding": x}

    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Return the input embedding unchanged (fit-to-data model)."""
        del kwargs
        return x

    def compute_loss(
        self, batch: dict[str, torch.Tensor], training: bool = True
    ) -> dict[str, torch.Tensor]:
        """Return the precomputed loss carried in ``batch`` (else zero)."""
        del training
        return {"loss": batch["loss"] if "loss" in batch else torch.tensor(0.0)}

    # ------------------------------------------------------------------
    # Checkpoint management
    # ------------------------------------------------------------------

    def save_checkpoint(self, dir_path: str | Path, overwrite: bool = True) -> None:
        """Persist the last-run payload as JSON to ``dir_path``."""
        dir_path = Path(dir_path)
        if dir_path.exists() and not overwrite:
            raise FileExistsError(f"Checkpoint path exists: {dir_path}")
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "model": "CatBoostMultiviewModel",
            "last_run_payload": self._last_run_payload,
        }
        dir_path.write_text(
            json.dumps(_to_json_safe(state), indent=2), encoding="utf-8"
        )

    def load_checkpoint(self, dir_path: str | Path, adata: ad.AnnData) -> None:
        """Load the last-run payload from the JSON checkpoint at ``dir_path``."""
        del adata
        dir_path = Path(dir_path)
        state = json.loads(dir_path.read_text(encoding="utf-8"))
        self._last_run_payload = state.get("last_run_payload")
