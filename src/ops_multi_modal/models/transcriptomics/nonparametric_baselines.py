"""Non-parametric baselines for perturbation prediction evaluation.

MeanBaselineModel: predicts the mean training treatment effect for every
    unseen perturbation.
BootstrapErrorModel: estimates the experimental noise floor via hierarchical
    bootstrapping of cells (and batches) to produce a single "noisy" treatment
    effect estimate per perturbation.
"""

from __future__ import annotations

import json
import logging
from abc import abstractmethod
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import torch

from ops_multi_modal.evaluation import (
    compute_or_load_presage_degs,
)
from ops_multi_modal.models.base import BaseModel
from ops_multi_modal.models.transcriptomics.tabicl_multiview import (
    _build_presage_evaluator,
    _build_rna_logfc_adata,
    _normalize_labels,
    _to_json_safe,
    _validate_split_disjointness,
)
from ops_multi_modal.utils import (
    load_split_json,
    normalize_perturbation_label,
    to_dense_float32,
)

log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Shared base class
# ------------------------------------------------------------------


class _NonParametricPresageBaseline(BaseModel):
    """Shared infrastructure for non-parametric PRESAGE baselines.

    Subclasses only need to implement ``_compute_predictions`` which produces
    val/test prediction arrays.  Everything else (data loading, evaluator setup,
    metric logging, checkpoint writing) lives here.
    """

    def __init__(
        self,
        modality: str = "transcriptomics",
        split_json_path: str | None = None,
        split_id: int = 0,
        control_label: str = "control",
        perturbation_key: str = "perturbation",
        batch_key: str | None = "Batch",
        presage_data_root: str | None = (
            "/hpc/projects/icd.fast.ops/multpert/presage/data"
        ),
        degs_cache_dir: str | None = None,
        log_raw_eval_metrics: bool = True,
        strict_split_checks: bool = True,
        # train.py compatibility
        pct_train: float = 1.0,
        pct_train_seed: int = 42,
        # train.py compatibility
        batch_size: int = 128,
        max_epochs: int = 1,
        accelerator: str = "auto",
        devices: str = "auto",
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
        self.log_raw_eval_metrics = bool(log_raw_eval_metrics)
        self.strict_split_checks = bool(strict_split_checks)
        self.pct_train = float(pct_train)
        self.pct_train_seed = int(pct_train_seed)
        # train.py compat (unused but accepted so Hydra instantiation works)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.accelerator = accelerator
        self.devices = devices

    # -- helpers -------------------------------------------------------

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
                "Datamodule must expose `adata_rna` or `data_file_path`."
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

    # -- abstract method -----------------------------------------------

    @abstractmethod
    def _compute_predictions(
        self,
        adata: ad.AnnData,
        gene_matrix: np.ndarray,
        gene_index: dict[str, int],
        gene_names: list[str],
        fold_splits: dict[str, list[str]],
        seed: int,
    ) -> dict[str, dict[str, Any]]:
        """Return ``{split_name: {perturbations, predictions, true_values}}``."""

    # -- fit -----------------------------------------------------------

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
        """Load data, compute predictions, evaluate, return metrics."""
        del data_path, perturbation_key, context_key, train_ratio, val_ratio
        del test_ratio, n_cells, counts_layer, max_epochs, accelerator, devices
        del save_representations

        if datamodule is None:
            raise ValueError(
                f"{self.__class__.__name__} requires an external datamodule."
            )
        if hasattr(datamodule, "setup"):
            datamodule.setup()

        # -- resolve splits --
        fold_id = int(getattr(datamodule, "split_id", self.split_id))
        split_json_path_raw = getattr(
            datamodule, "split_json_path", str(self.split_json_path)
        )
        split_json_path = Path(str(split_json_path_raw))
        if not split_json_path.exists():
            raise FileNotFoundError(f"Split JSON not found: {split_json_path}")
        fold_splits = load_split_json(
            split_json_path=split_json_path, split_id=fold_id
        )
        fold_splits = {
            k: _normalize_labels(v, self.control_label) for k, v in fold_splits.items()
        }
        if self.pct_train < 1.0:
            rng = np.random.RandomState(self.pct_train_seed)
            train_all = fold_splits["train"]
            n_keep = max(1, int(len(train_all) * self.pct_train))
            fold_splits["train"] = sorted(rng.choice(train_all, size=n_keep, replace=False))
            log.info(
                "[%s] pct_train=%.2f: subsampled %d -> %d train perturbations",
                self.__class__.__name__,
                self.pct_train,
                len(train_all),
                len(fold_splits["train"]),
            )
        _validate_split_disjointness(
            fold_splits=fold_splits, strict=self.strict_split_checks
        )
        model_tag = self.__class__.__name__
        log.info("[%s] fold=%d", model_tag, fold_id)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        # -- build ground-truth treatment effects --
        adata = self._prepare_adata_from_datamodule(datamodule=datamodule)
        log.info(
            "[%s] AnnData: n_obs=%d n_vars=%d",
            model_tag, adata.n_obs, adata.n_vars,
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
        gene_index: dict[str, int] = {p: i for i, p in enumerate(pert_labels.tolist())}
        gene_names = adata_logfc.var_names.astype(str).tolist()
        log.info(
            "[%s] logFC table: n_perturbations=%d n_genes=%d",
            model_tag,
            gene_matrix.shape[0],
            gene_matrix.shape[1],
        )

        # -- baseline-specific predictions --
        split_payloads = self._compute_predictions(
            adata=adata,
            gene_matrix=gene_matrix,
            gene_index=gene_index,
            gene_names=gene_names,
            fold_splits=fold_splits,
            seed=seed,
        )

        # -- PRESAGE evaluator setup --
        dataset_name = str(getattr(datamodule, "dataset", "presage"))
        deg_cache_dir = self.degs_cache_dir or (
            logs_dir / f"{model_tag.lower()}_degs"
        )
        degs = compute_or_load_presage_degs(
            adata=adata,
            perturbation_key=self.perturbation_key,
            control_label=self.control_label,
            cache_dir=deg_cache_dir,
            top_n_genes=2000,
        )
        evaluator, _train_eval_keys, _train_eval_tgts = (
            _build_presage_evaluator(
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
        )

        # -- evaluate --
        val_payload = split_payloads["val"]
        test_payload = split_payloads["test"]

        val_raw, val_summary = evaluator.evaluate_split(
            pert_keys=np.asarray(val_payload["perturbations"], dtype=object),
            tgts=np.asarray(val_payload["true_values"], dtype=np.float32),
            preds=np.asarray(val_payload["predictions"], dtype=np.float32),
            test=False,
        )
        test_raw, test_summary = evaluator.evaluate_split(
            pert_keys=np.asarray(test_payload["perturbations"], dtype=object),
            tgts=np.asarray(test_payload["true_values"], dtype=np.float32),
            preds=np.asarray(test_payload["predictions"], dtype=np.float32),
            test=True,
            train_pert_keys=_train_eval_keys,
            train_tgts=_train_eval_tgts,
        )
        log.info("[%s] val summary: %s", model_tag, val_summary)
        log.info("[%s] test summary: %s", model_tag, test_summary)

        # -- log to wandb --
        val_log: dict[str, float] = {}
        test_log: dict[str, float] = {}
        val_log.update(
            self._build_metric_log_payload(
                prefix="val", metrics=val_summary
            )
        )
        val_log.update(
            self._build_metric_log_payload(
                prefix="val_raw", metrics=val_raw
            )
        )
        test_log.update(
            self._build_metric_log_payload(
                prefix="test", metrics=test_summary
            )
        )
        test_log.update(
            self._build_metric_log_payload(
                prefix="test_raw", metrics=test_raw
            )
        )
        if val_log:
            self._log_metrics(logger, val_log, step=0)
        if test_log:
            self._log_metrics(logger, test_log, step=0)

        # -- write JSON files --
        tag = model_tag.lower()
        val_metrics_path = logs_dir / f"{tag}_val_metrics.json"
        test_metrics_path = logs_dir / f"{tag}_test_metrics.json"
        val_metrics_path.write_text(
            json.dumps(
                _to_json_safe({"summary": val_summary, "raw": val_raw}),
                indent=2,
            ),
            encoding="utf-8",
        )
        test_metrics_path.write_text(
            json.dumps(
                _to_json_safe(
                    {"summary": test_summary, "raw": test_raw}
                ),
                indent=2,
            ),
            encoding="utf-8",
        )

        return {
            "fold_id": fold_id,
            "presage_val_metrics": val_summary,
            "presage_test_metrics": test_summary,
            "presage_val_metrics_file": str(val_metrics_path),
            "presage_test_metrics_file": str(test_metrics_path),
        }

    # -- BaseModel stubs -----------------------------------------------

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
        return {"loss": batch.get("loss", torch.tensor(0.0))}

    def save_checkpoint(self, dir_path: str | Path, overwrite: bool = True) -> None:
        dir_path = Path(dir_path)
        if dir_path.exists() and not overwrite:
            raise FileExistsError(f"Checkpoint path exists: {dir_path}")
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        dir_path.write_text(
            json.dumps({"model": self.__class__.__name__}, indent=2),
            encoding="utf-8",
        )


# ------------------------------------------------------------------
# 1. Mean baseline
# ------------------------------------------------------------------


class MeanBaselineModel(_NonParametricPresageBaseline):
    """Predict the mean training treatment effect for every unseen perturbation."""

    def _compute_predictions(
        self,
        adata: ad.AnnData,
        gene_matrix: np.ndarray,
        gene_index: dict[str, int],
        gene_names: list[str],
        fold_splits: dict[str, list[str]],
        seed: int,
    ) -> dict[str, dict[str, Any]]:
        del adata, gene_names, seed
        train_indices = [gene_index[p] for p in fold_splits["train"] if p in gene_index]
        if not train_indices:
            raise ValueError("No training perturbations found in gene_index.")
        mean_effect = np.mean(
            gene_matrix[train_indices], axis=0, keepdims=True
        ).astype(np.float32)
        log.info(
            "[MeanBaseline] mean effect from %d training perts",
            len(train_indices),
        )

        result: dict[str, dict[str, Any]] = {}
        for split_name in ("val", "test"):
            split_perts = [p for p in fold_splits[split_name] if p in gene_index]
            n = len(split_perts)
            result[split_name] = {
                "perturbations": split_perts,
                "predictions": np.tile(mean_effect, (n, 1)).astype(np.float32),
                "true_values": np.vstack(
                    [gene_matrix[gene_index[p]] for p in split_perts]
                ).astype(np.float32),
            }
            log.info("[MeanBaseline] %s: %d perturbations", split_name, n)
        return result


# ------------------------------------------------------------------
# 2. Bootstrap experimental error
# ------------------------------------------------------------------


def _pseudobulk_from_counts(raw_counts: np.ndarray) -> np.ndarray:
    """Sum counts across cells, normalize-total (1e4), log1p.

    Parameters
    ----------
    raw_counts
        Dense or sparse matrix of shape ``(n_cells, n_genes)``.

    Returns
    -------
    np.ndarray
        Pseudobulk profile of shape ``(n_genes,)``.
    """
    summed = np.asarray(raw_counts.sum(axis=0), dtype=np.float64).ravel()
    total = summed.sum()
    if total > 0:
        summed = summed / total * 1e4
    return np.log1p(summed).astype(np.float32)


class BootstrapErrorModel(_NonParametricPresageBaseline):
    """Estimate the experimental noise floor via hierarchical bootstrapping.

    For each perturbation the bootstrap resamples batches (outer) and cells
    within batches (inner) with replacement for both perturbed and control
    cells, then recomputes the treatment effect.  The resulting prediction is
    one "noisy" replicate; running with different seeds via ``--multirun``
    yields the full error distribution.
    """

    def __init__(
        self,
        *,
        bootstrap_seed: int = 42,
        n_bootstrap_outer: int | None = None,
        n_bootstrap_inner: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.bootstrap_seed = int(bootstrap_seed)
        self.n_bootstrap_outer = (
            int(n_bootstrap_outer) if n_bootstrap_outer is not None else None
        )
        self.n_bootstrap_inner = (
            int(n_bootstrap_inner) if n_bootstrap_inner is not None else None
        )

    # ------------------------------------------------------------------

    def _bootstrap_single_perturbation(
        self,
        adata: ad.AnnData,
        pert_label: str,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Produce one hierarchical bootstrap treatment-effect estimate.

        Returns shape ``(n_genes,)``.
        """
        labels = adata.obs[self.perturbation_key].astype(str).to_numpy()
        has_batch = self.batch_key is not None and self.batch_key in adata.obs
        if has_batch:
            batches = adata.obs[self.batch_key].astype(str).to_numpy()
        else:
            batches = np.zeros(len(adata), dtype="U1")

        # Group indices by batch for perturbed and control cells
        pert_by_batch: dict[str, np.ndarray] = {}
        ctrl_by_batch: dict[str, np.ndarray] = {}
        for batch in np.unique(batches):
            batch_mask = batches == batch
            pert_idx = np.flatnonzero(batch_mask & (labels == pert_label))
            ctrl_idx = np.flatnonzero(batch_mask & (labels == self.control_label))
            if pert_idx.size > 0 and ctrl_idx.size > 0:
                pert_by_batch[batch] = pert_idx
                ctrl_by_batch[batch] = ctrl_idx

        if not pert_by_batch:
            log.warning(
                "[Bootstrap] No valid batch for '%s'; zeros",
                pert_label,
            )
            return np.zeros(adata.n_vars, dtype=np.float32)

        available_batches = sorted(pert_by_batch.keys())
        n_outer = self.n_bootstrap_outer or len(available_batches)

        # Resample batches with replacement
        resampled_batches = rng.choice(available_batches, size=n_outer, replace=True)

        pert_profiles: list[np.ndarray] = []
        ctrl_profiles: list[np.ndarray] = []
        for batch in resampled_batches:
            p_idx = pert_by_batch[batch]
            c_idx = ctrl_by_batch[batch]
            n_inner_p = self.n_bootstrap_inner or len(p_idx)
            n_inner_c = self.n_bootstrap_inner or len(c_idx)
            # Resample cells with replacement
            boot_p = rng.choice(p_idx, size=n_inner_p, replace=True)
            boot_c = rng.choice(c_idx, size=n_inner_c, replace=True)
            if self._data_is_lognorm:
                pert_profiles.append(
                    np.asarray(adata.X[boot_p].mean(axis=0), dtype=np.float32).ravel()
                )
                ctrl_profiles.append(
                    np.asarray(adata.X[boot_c].mean(axis=0), dtype=np.float32).ravel()
                )
            else:
                pert_profiles.append(_pseudobulk_from_counts(adata.X[boot_p]))
                ctrl_profiles.append(_pseudobulk_from_counts(adata.X[boot_c]))

        # Average across bootstrap batches, then subtract control
        pert_mean = np.mean(pert_profiles, axis=0).astype(np.float32)
        ctrl_mean = np.mean(ctrl_profiles, axis=0).astype(np.float32)
        delta: np.ndarray = pert_mean - ctrl_mean
        return delta

    # ------------------------------------------------------------------

    def _compute_predictions(
        self,
        adata: ad.AnnData,
        gene_matrix: np.ndarray,
        gene_index: dict[str, int],
        gene_names: list[str],
        fold_splits: dict[str, list[str]],
        seed: int,
    ) -> dict[str, dict[str, Any]]:
        del gene_names
        rng = np.random.default_rng(self.bootstrap_seed)

        # Detect if data is already log-normalized (guide-level pseudobulk)
        X_sample = to_dense_float32(adata.X[: min(100, adata.n_obs)])
        self._data_is_lognorm = float(X_sample.max()) <= 1000
        if self._data_is_lognorm:
            log.info("[Bootstrap] Detected log-normalized data; using mean aggregation")

        result: dict[str, dict[str, Any]] = {}
        for split_name in ("val", "test"):
            split_perts = [p for p in fold_splits[split_name] if p in gene_index]
            preds_list: list[np.ndarray] = []
            for pert in split_perts:
                delta = self._bootstrap_single_perturbation(adata, pert, rng)
                preds_list.append(delta)
            preds = np.vstack(preds_list) if preds_list else np.zeros(
                (0, gene_matrix.shape[1]), dtype=np.float32
            )
            tgts = (
                np.vstack(
                    [gene_matrix[gene_index[p]] for p in split_perts]
                ).astype(np.float32)
                if split_perts
                else np.zeros(
                    (0, gene_matrix.shape[1]), dtype=np.float32
                )
            )
            result[split_name] = {
                "perturbations": split_perts,
                "predictions": preds.astype(np.float32),
                "true_values": tgts,
            }
            log.info("[Bootstrap] %s: %d perturbations", split_name, len(split_perts))
        return result
