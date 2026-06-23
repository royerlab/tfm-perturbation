"""Fine-tuned TabICL model with learnable context tokens (ContextTuner)."""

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
from omegaconf import DictConfig, OmegaConf
from sklearn.decomposition import PCA  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
from tabicl.tuning import ContextTuner  # type: ignore[import-untyped]

from pfn_perturbation.evaluation import (
    compute_or_load_presage_degs,
)
from pfn_perturbation.models.base import BaseModel
from pfn_perturbation.models.transcriptomics.tabicl_multiview import (
    _build_pickle_modality_table,
    _build_presage_evaluator,
    _build_rna_logfc_adata,
    _fuse_equal_weight_split,
    _fuse_uncertainty_weighted_split,
    _learn_modality_uncertainty_calibration,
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

# Same defaults as TabICLMultiviewModel for checkpoint resolution.
TABICL_REGRESSOR_DEFAULTS: dict[str, Any] = {
    "n_estimators": 8,
    "norm_methods": None,
    "feat_shuffle_method": "latin",
    "outlier_threshold": 4.0,
    "batch_size": 8,
    "model_path": None,
    "allow_auto_download": True,
    "checkpoint_version": "tabicl-regressor-v2-20260212.ckpt",
    "device": None,
    "use_amp": "auto",
    "use_fa3": "auto",
    "offload_mode": "auto",
    "disk_offload_dir": None,
    "random_state": 42,
    "n_jobs": None,
    "verbose": False,
    "inference_config": None,
}


class TabICLFineTunedModel(BaseModel):
    """Fine-tuned TabICL model using ContextTuner with batched PCA components.

    Instead of running 128 independent frozen TabICLRegressor fits (one per
    Y PCA component), this model fine-tunes shared learnable context tokens
    via ContextTuner.  All PCA components are batched along the B dimension
    in a single forward pass.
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
        fusion_weighting_mode: str = "none",
        uncertainty_weight_epsilon: float = 1e-8,
        modality_pickle_paths: Mapping[str, Any] | None = None,
        tabicl_regressor: Mapping[str, Any] | DictConfig | None = None,
        presage_data_root: str
        | None = "/hpc/projects/icd.fast.ops/multpert/presage/data",
        degs_cache_dir: str | None = None,
        # Fine-tuning parameters
        n_context_tokens: int = 32,
        n_steps: int = 200,
        tuning_lr: float = 1e-3,
        tuning_weight_decay: float = 1e-5,
        context_fraction: float = 0.8,
        kl_weight: float = 0.0,
        use_context_only: bool = False,
        pca_batch_size: int = 32,
        tuning_device: str | None = None,
        log_every_n_steps: int = 10,
        eval_every_n_steps: int = 50,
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
        fusion_weighting_mode = str(fusion_weighting_mode).lower()
        if fusion_weighting_mode not in {"none", "global", "variance_modulated"}:
            raise ValueError(
                "fusion_weighting_mode must be one of {'none', 'global', 'variance_modulated'}."
            )
        self.fusion_weighting_mode = fusion_weighting_mode
        self.uncertainty_weight_epsilon = float(uncertainty_weight_epsilon)
        self.modality_pickle_paths = self._coerce_modality_mapping(
            modality_pickle_paths
        )
        self._tabicl_regressor_config = self._coerce_tabicl_regressor_config(
            tabicl_regressor
        )
        self.checkpoint_version = str(
            self._tabicl_regressor_config["checkpoint_version"]
        )
        self.model_path = self._tabicl_regressor_config["model_path"]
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
        # Fine-tuning params
        self.n_context_tokens = int(n_context_tokens)
        self.n_steps = int(n_steps)
        self.tuning_lr = float(tuning_lr)
        self.tuning_weight_decay = float(tuning_weight_decay)
        self.context_fraction = float(context_fraction)
        self.kl_weight = float(kl_weight)
        self.use_context_only = bool(use_context_only)
        self.pca_batch_size = max(1, int(pca_batch_size))
        self.tuning_device = tuning_device
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self.eval_every_n_steps = int(eval_every_n_steps)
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
    # Config coercion helpers (mirrored from TabICLMultiviewModel)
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
    def _coerce_tabicl_regressor_config(
        config: Mapping[str, Any] | DictConfig | None,
    ) -> dict[str, Any]:
        if config is None:
            resolved: dict[str, Any] = {}
        elif isinstance(config, DictConfig):
            container = OmegaConf.to_container(config, resolve=True)
            if not isinstance(container, dict):
                raise TypeError("tabicl_regressor must resolve to a mapping.")
            resolved = dict(container)
        else:
            resolved = dict(config)
        return {**TABICL_REGRESSOR_DEFAULTS, **resolved}

    # ------------------------------------------------------------------
    # Logging helpers (mirrored from TabICLMultiviewModel)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # AnnData preparation (mirrored from TabICLMultiviewModel)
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
                "Datamodule must expose `adata_rna` or `data_file_path` for TabICL finetuned."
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

    # ------------------------------------------------------------------
    # Core: per-modality fine-tuning with ContextTuner
    # ------------------------------------------------------------------

    def _fit_single_modality(
        self,
        modality_name: str,
        feature_map: Mapping[str, np.ndarray],
        fold_splits: dict[str, list[str]],
        gene_index: Mapping[str, int],
        gene_matrix: np.ndarray,
        logger: Any = None,
    ) -> dict[str, Any]:
        modality_start = time.perf_counter()

        # --- Filter splits to available perturbations ---
        available = set(feature_map.keys()) & set(gene_index.keys())
        split_labels = _split_labels_for_modality(
            split_labels=fold_splits,
            available_labels=available,
            control_label=self.control_label,
        )
        log.info(
            "[FineTuned][%s] overlap: train=%d val=%d test=%d (available=%d)",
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
                "[FineTuned][%s] pct_train=%.2f: subsampled %d -> %d train perturbations",
                modality_name,
                self.pct_train,
                len(split_labels["train"]),
                len(train_labels),
            )
        if not train_labels:
            raise ValueError("No train perturbations available for this modality.")

        # --- Stack train data ---
        x_train = np.vstack([feature_map[p] for p in train_labels]).astype(np.float32)
        y_train = np.vstack([gene_matrix[gene_index[p]] for p in train_labels]).astype(
            np.float32
        )

        max_valid_x = min(x_train.shape[0], x_train.shape[1])
        max_valid_y = min(y_train.shape[0], y_train.shape[1])
        if max_valid_x <= 1 or max_valid_y <= 1:
            raise ValueError("Insufficient train samples/features for PCA + TabICL.")
        x_eff = min(self.x_pca_n_components, max_valid_x)
        y_eff = min(self.y_pca_n_components, max_valid_y)
        log.info(
            "[FineTuned][%s] feature_dim=%d train_n=%d x_pca(%d→%d) y_pca(%d→%d)",
            modality_name,
            x_train.shape[1],
            x_train.shape[0],
            self.x_pca_n_components,
            x_eff,
            self.y_pca_n_components,
            y_eff,
        )

        # --- Fit scalers + PCA on train ---
        rep_scaler = StandardScaler() if self.scale_representation else None
        gene_scaler = StandardScaler() if self.scale_genes else None
        x_train_s = rep_scaler.fit_transform(x_train) if rep_scaler else x_train
        y_train_s = gene_scaler.fit_transform(y_train) if gene_scaler else y_train

        rep_pca = PCA(n_components=x_eff)
        gene_pca = PCA(n_components=y_eff)
        x_train_pca = rep_pca.fit_transform(x_train_s).astype(np.float32)
        y_train_pca = gene_pca.fit_transform(y_train_s).astype(np.float32)

        # Zero-pad X if effective < requested
        if x_train_pca.shape[1] < self.x_pca_n_components:
            x_train_pca = np.pad(
                x_train_pca,
                ((0, 0), (0, self.x_pca_n_components - x_train_pca.shape[1])),
                mode="constant",
            ).astype(np.float32)

        # --- Prepare query splits (val/test) ---
        split_tables: dict[str, dict[str, Any]] = {}
        split_payloads: dict[str, dict[str, Any]] = {}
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
                }
                continue
            x_query = np.vstack([feature_map[p] for p in labels]).astype(np.float32)
            y_true = np.vstack([gene_matrix[gene_index[p]] for p in labels]).astype(
                np.float32
            )
            x_query_s = rep_scaler.transform(x_query) if rep_scaler else x_query
            x_query_pca = rep_pca.transform(x_query_s).astype(np.float32)
            if x_query_pca.shape[1] < self.x_pca_n_components:
                x_query_pca = np.pad(
                    x_query_pca,
                    ((0, 0), (0, self.x_pca_n_components - x_query_pca.shape[1])),
                    mode="constant",
                ).astype(np.float32)
            split_payloads[split_name] = {
                "labels": labels,
                "y_true": y_true,
                "x_query_pca": x_query_pca,
            }

        # --- Resolve device ---
        if self.tuning_device is not None:
            device = torch.device(self.tuning_device)
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        # --- Create ContextTuner ---
        tuner = ContextTuner.from_pretrained(
            task="regression",
            n_context_tokens=self.n_context_tokens,
            checkpoint_version=self.checkpoint_version,
            model_path=self.model_path,
            device=device,
        )
        tuner.model.eval()

        # --- Training loop: batch all PCA components along B ---
        n_train = len(train_labels)
        n_pcs = y_eff
        x_train_t = torch.from_numpy(x_train_pca).to(device)  # (N_train, H)
        y_train_pca_t = torch.from_numpy(y_train_pca).to(device)  # (N_train, n_pcs)

        optimizer = torch.optim.AdamW(
            [tuner.context_tokens],
            lr=self.tuning_lr,
            weight_decay=self.tuning_weight_decay,
        )
        rng = torch.Generator(device="cpu")
        rng.manual_seed(42)

        ctx_size = max(1, int(n_train * self.context_fraction))
        qry_size = n_train - ctx_size

        log.info(
            "[FineTuned][%s] Training: n_steps=%d n_pcs=%d n_train=%d ctx=%d qry=%d device=%s",
            modality_name,
            self.n_steps,
            n_pcs,
            n_train,
            ctx_size,
            qry_size,
            device,
        )

        pca_bs = min(self.pca_batch_size, n_pcs)
        n_pca_chunks = (n_pcs + pca_bs - 1) // pca_bs

        for step in range(self.n_steps):
            perm = torch.randperm(n_train, generator=rng)
            ctx_idx = perm[:ctx_size]
            qry_idx = perm[ctx_size : ctx_size + qry_size]

            x_combined = torch.cat(
                [x_train_t[ctx_idx], x_train_t[qry_idx]], dim=0
            )  # (ctx+qry, H)
            y_ctx_all = y_train_pca_t[ctx_idx].T.contiguous()  # (n_pcs, ctx_size)
            y_qry_all = y_train_pca_t[qry_idx].T.contiguous()  # (n_pcs, qry_size)

            optimizer.zero_grad()
            total_task_loss = 0.0
            total_kl_loss = 0.0
            for chunk_i in range(n_pca_chunks):
                pc_start = chunk_i * pca_bs
                pc_end = min(pc_start + pca_bs, n_pcs)
                chunk_size = pc_end - pc_start

                X_batch = x_combined.unsqueeze(0).expand(chunk_size, -1, -1)
                y_ctx = y_ctx_all[pc_start:pc_end]
                y_qry = y_qry_all[pc_start:pc_end]

                if self.kl_weight > 0:
                    pred, frozen_pred = tuner(
                        X_batch,
                        y_train=y_ctx,
                        use_context_only=self.use_context_only,
                        return_frozen=True,
                    )
                else:
                    pred = tuner(
                        X_batch,
                        y_train=y_ctx,
                        use_context_only=self.use_context_only,
                    )

                chunk_task = ContextTuner._pinball_loss(
                    pred.reshape(-1, pred.shape[-1]),
                    y_qry.reshape(-1),
                )
                if self.kl_weight > 0:
                    chunk_kl = ContextTuner._kl_loss(
                        pred.reshape(-1, pred.shape[-1]),
                        frozen_pred.reshape(-1, frozen_pred.shape[-1]),
                        is_classification=False,
                    )
                    chunk_loss = (
                        1 - self.kl_weight
                    ) * chunk_task + self.kl_weight * chunk_kl
                    total_kl_loss += chunk_kl.item()
                else:
                    chunk_loss = chunk_task
                # Scale gradient by chunk fraction for correct accumulation
                (chunk_loss / n_pca_chunks).backward()
                total_task_loss += chunk_task.item()

            optimizer.step()
            loss_val = total_task_loss / n_pca_chunks
            task_loss_val = total_task_loss / n_pca_chunks
            kl_val = total_kl_loss / n_pca_chunks

            if (step + 1) % self.log_every_n_steps == 0 or step == 0:
                msg = f"[FineTuned][{modality_name}] step {step + 1}/{self.n_steps}  loss={loss_val:.4f}"
                loss_metrics: dict[str, float] = {
                    f"train/{modality_name}/loss": loss_val
                }
                if self.kl_weight > 0:
                    msg += f"  task={task_loss_val:.4f}  kl={kl_val:.4f}"
                    loss_metrics[f"train/{modality_name}/task_loss"] = task_loss_val
                    loss_metrics[f"train/{modality_name}/kl_loss"] = kl_val
                log.info(msg)
                self._log_metrics(logger, loss_metrics, step=step + 1)

            # Periodic validation in PCA space
            if (
                self.eval_every_n_steps > 0
                and (step + 1) % self.eval_every_n_steps == 0
            ):
                val_payload = split_payloads.get("val")
                if val_payload is not None:
                    tuner.eval()
                    x_val_t = torch.from_numpy(val_payload["x_query_pca"]).to(device)
                    y_val_true_s = (
                        gene_scaler.transform(val_payload["y_true"])
                        if gene_scaler
                        else val_payload["y_true"]
                    )
                    y_val_pca = gene_pca.transform(y_val_true_s).astype(np.float32)
                    y_val_pca_t = torch.from_numpy(y_val_pca).to(device)

                    x_combined_val = torch.cat([x_train_t, x_val_t], dim=0)
                    y_ctx_val = y_train_pca_t.T.contiguous()
                    pred_chunks = []
                    with torch.no_grad():
                        for ci in range(n_pca_chunks):
                            ps, pe = ci * pca_bs, min((ci + 1) * pca_bs, n_pcs)
                            Xv = x_combined_val.unsqueeze(0).expand(pe - ps, -1, -1)
                            pred_chunks.append(
                                tuner(
                                    Xv,
                                    y_train=y_ctx_val[ps:pe],
                                    use_context_only=self.use_context_only,
                                )
                            )
                    out_val = torch.cat(pred_chunks, dim=0)
                    pred_mean = out_val.mean(dim=-1).T  # (n_query, n_pcs)
                    val_mse = ((pred_mean - y_val_pca_t) ** 2).mean().item()
                    val_loss = ContextTuner._pinball_loss(
                        out_val.reshape(-1, out_val.shape[-1]),
                        y_val_pca_t.T.contiguous().reshape(-1),
                    ).item()
                    self._log_metrics(
                        logger,
                        {
                            f"val/{modality_name}/mse_pca": val_mse,
                            f"val/{modality_name}/loss": val_loss,
                        },
                        step=step + 1,
                    )
                    log.info(
                        "[FineTuned][%s] step %d val_mse_pca=%.4f val_loss=%.4f",
                        modality_name,
                        step + 1,
                        val_mse,
                        val_loss,
                    )
                    tuner.train()

        # --- Prediction for val/test (with latin-hypercube ensembling) ---
        from tabicl.sklearn.preprocessing import Shuffler

        tuner.eval()
        n_estimators = int(self._tabicl_regressor_config.get("n_estimators", 1))
        feat_shuffle_method = str(
            self._tabicl_regressor_config.get("feat_shuffle_method", "none")
        )
        shuffler = Shuffler(
            n_elements=x_train_t.shape[1],
            method=feat_shuffle_method,
            random_state=int(self._tabicl_regressor_config.get("random_state", 42)),
        )
        patterns = shuffler.shuffle(n_estimators)

        for split_name, payload in split_payloads.items():
            x_query_t = torch.from_numpy(payload["x_query_pca"]).to(device)
            y_ctx = y_train_pca_t.T.contiguous()  # (n_pcs, n_train)

            ensemble_means, ensemble_vars = [], []
            for perm in patterns:
                perm_t = torch.tensor(perm, device=device)
                x_combined = torch.cat(
                    [x_train_t[:, perm_t], x_query_t[:, perm_t]], dim=0
                )
                out_chunks_m, out_chunks_v = [], []
                with torch.no_grad():
                    for ci in range(n_pca_chunks):
                        ps, pe = ci * pca_bs, min((ci + 1) * pca_bs, n_pcs)
                        Xb = x_combined.unsqueeze(0).expand(pe - ps, -1, -1)
                        out = tuner(
                            Xb,
                            y_train=y_ctx[ps:pe],
                            use_context_only=self.use_context_only,
                        )
                        out_chunks_m.append(out.mean(dim=-1).cpu().numpy().T)
                        out_chunks_v.append(out.var(dim=-1).cpu().numpy().T)
                ensemble_means.append(np.hstack(out_chunks_m))
                ensemble_vars.append(np.hstack(out_chunks_v))

            mean_pca = np.mean(ensemble_means, axis=0)  # (n_query, n_pcs)
            variance_pca = np.mean(ensemble_vars, axis=0) + np.var(
                ensemble_means, axis=0
            )

            # Inverse PCA + scaler to gene space
            mean_gene_s = gene_pca.inverse_transform(mean_pca)
            mean_gene = (
                gene_scaler.inverse_transform(mean_gene_s)
                if gene_scaler
                else mean_gene_s
            )

            components_sq = np.square(gene_pca.components_.astype(np.float32))
            variance_gene_s = variance_pca.astype(np.float32) @ components_sq
            if gene_scaler is not None and hasattr(gene_scaler, "scale_"):
                scale_sq = np.square(gene_scaler.scale_.astype(np.float32))
                variance_gene = variance_gene_s * scale_sq[None, :]
            else:
                variance_gene = variance_gene_s

            split_tables[split_name] = {
                "perturbations": payload["labels"],
                "predictions": mean_gene.astype(np.float32),
                "mean_predictions": mean_gene.astype(np.float32),
                "variance_predictions": np.clip(
                    variance_gene.astype(np.float32), a_min=0.0, a_max=None
                ),
                "true_values": payload["y_true"].astype(np.float32),
            }
            log.info(
                "[FineTuned][%s][%s] complete: n_perturbations=%d",
                modality_name,
                split_name,
                len(payload["labels"]),
            )

        elapsed = time.perf_counter() - modality_start
        if self.log_timing:
            log.info("[FineTuned][%s] modality elapsed %.1fs", modality_name, elapsed)

        return {
            "available_perturbations": sorted(available),
            "split_tables": split_tables,
            "split_counts": {k: len(v) for k, v in split_labels.items()},
            "x_pca_requested_components": self.x_pca_n_components,
            "x_pca_effective_components": x_eff,
            "x_pca_padding_applied": x_eff < self.x_pca_n_components,
            "y_pca_requested_components": self.y_pca_n_components,
            "y_pca_effective_components": y_eff,
        }

    # ------------------------------------------------------------------
    # Concatenated mode: all modalities → single rich feature vector
    # ------------------------------------------------------------------

    def _fit_concatenated(
        self,
        feature_maps: dict[str, dict[str, np.ndarray]],
        fold_splits: dict[str, list[str]],
        gene_index: dict[str, int],
        gene_matrix: np.ndarray,
        logger: Any = None,
    ) -> dict[str, dict[str, Any]]:
        """Fit with concatenated per-modality features + ContextTuner fine-tuning."""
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

        if self.concat_impute_missing:
            usable = any_avail
        else:
            usable = all_avail or set()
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
            log.info(
                "[FineTuned][concat] pct_train=%.2f: subsampled %d -> %d train perturbations",
                self.pct_train,
                len(split_labels["train"]),
                len(train_labels),
            )
        if not train_labels:
            raise ValueError("No common train perturbations for concat mode.")
        log.info(
            "[FineTuned][concat] common perturbations: train=%d val=%d test=%d",
            len(train_labels),
            len(split_labels["val"]),
            len(split_labels["test"]),
        )

        # --- Y preparation ---
        y_train = np.vstack([gene_matrix[gene_index[p]] for p in train_labels]).astype(
            np.float32
        )
        gene_scaler = StandardScaler() if self.scale_genes else None
        y_train_scaled = (
            gene_scaler.fit_transform(y_train) if gene_scaler is not None else y_train
        )

        # --- Per-modality X decomposition + concatenation ---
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
                "[FineTuned][concat] %s: feature_dim=%d -> rank=%d, imputed=%d/%d",
                mod_name,
                x_mod_fit.shape[1],
                rank,
                n_imputed,
                len(train_labels),
            )

        x_train_concat = np.hstack(x_train_parts).astype(np.float32)
        log.info(
            "[FineTuned][concat] total X dim: %d (from %d modalities)",
            x_train_concat.shape[1],
            len(mod_names),
        )

        # --- Y PCA ---
        y_eff = min(
            self.y_pca_n_components, y_train_scaled.shape[0], y_train_scaled.shape[1]
        )
        gene_pca = PCA(n_components=y_eff)
        y_train_pca = gene_pca.fit_transform(y_train_scaled).astype(np.float32)

        # --- Build query data ---
        split_payloads: dict[str, dict[str, Any]] = {}
        for split_name in ("val", "test"):
            labels = split_labels[split_name]
            if not labels:
                continue
            x_parts: list[np.ndarray] = []
            for mod_name in mod_names:
                fm = feature_maps[mod_name]
                decomp_m, scaler_m, rank_m = modality_decomps[mod_name]
                avail = per_mod_avail[mod_name]
                avail_labels = [p for p in labels if p in avail]
                if avail_labels:
                    x_mod = np.vstack([fm[p] for p in avail_labels]).astype(np.float32)
                    x_sc = scaler_m.transform(x_mod) if scaler_m is not None else x_mod
                    x_decomposed = decomp_m.transform(x_sc).astype(np.float32)
                    avail_set = set(avail_labels)
                    x_mod_full = np.zeros((len(labels), rank_m), dtype=np.float32)
                    decomp_idx = 0
                    for row_idx, p in enumerate(labels):
                        if p in avail_set:
                            x_mod_full[row_idx] = x_decomposed[decomp_idx]
                            decomp_idx += 1
                    x_parts.append(x_mod_full)
                else:
                    x_parts.append(np.zeros((len(labels), rank_m), dtype=np.float32))
            x_concat = np.hstack(x_parts).astype(np.float32)
            y_true = np.vstack([gene_matrix[gene_index[p]] for p in labels]).astype(
                np.float32
            )
            split_payloads[split_name] = {
                "labels": labels,
                "y_true": y_true,
                "x_query": x_concat,
            }

        # --- Resolve device ---
        if self.tuning_device is not None:
            device = torch.device(self.tuning_device)
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        # --- Create ContextTuner ---
        tuner = ContextTuner.from_pretrained(
            task="regression",
            n_context_tokens=self.n_context_tokens,
            checkpoint_version=self.checkpoint_version,
            model_path=self.model_path,
            device=device,
        )
        tuner.model.eval()

        # --- Training loop: batch all PCA components along B ---
        n_train = len(train_labels)
        n_pcs = y_eff
        x_train_t = torch.from_numpy(x_train_concat).to(device)
        y_train_pca_t = torch.from_numpy(y_train_pca).to(device)

        optimizer = torch.optim.AdamW(
            [tuner.context_tokens],
            lr=self.tuning_lr,
            weight_decay=self.tuning_weight_decay,
        )
        rng = torch.Generator(device="cpu")
        rng.manual_seed(42)

        ctx_size = max(1, int(n_train * self.context_fraction))
        qry_size = n_train - ctx_size

        log.info(
            "[FineTuned][concat] Training: n_steps=%d n_pcs=%d n_train=%d ctx=%d qry=%d device=%s x_dim=%d",
            self.n_steps,
            n_pcs,
            n_train,
            ctx_size,
            qry_size,
            device,
            x_train_concat.shape[1],
        )

        pca_bs = min(self.pca_batch_size, n_pcs)
        n_pca_chunks = (n_pcs + pca_bs - 1) // pca_bs

        for step in range(self.n_steps):
            perm = torch.randperm(n_train, generator=rng)
            ctx_idx = perm[:ctx_size]
            qry_idx = perm[ctx_size : ctx_size + qry_size]

            x_combined = torch.cat([x_train_t[ctx_idx], x_train_t[qry_idx]], dim=0)
            y_ctx_all = y_train_pca_t[ctx_idx].T.contiguous()
            y_qry_all = y_train_pca_t[qry_idx].T.contiguous()

            optimizer.zero_grad()
            total_task_loss = 0.0
            total_kl_loss = 0.0
            for chunk_i in range(n_pca_chunks):
                pc_start = chunk_i * pca_bs
                pc_end = min(pc_start + pca_bs, n_pcs)
                chunk_size = pc_end - pc_start

                X_batch = x_combined.unsqueeze(0).expand(chunk_size, -1, -1)
                y_ctx = y_ctx_all[pc_start:pc_end]
                y_qry = y_qry_all[pc_start:pc_end]

                if self.kl_weight > 0:
                    pred, frozen_pred = tuner(
                        X_batch,
                        y_train=y_ctx,
                        use_context_only=self.use_context_only,
                        return_frozen=True,
                    )
                else:
                    pred = tuner(
                        X_batch,
                        y_train=y_ctx,
                        use_context_only=self.use_context_only,
                    )

                chunk_task = ContextTuner._pinball_loss(
                    pred.reshape(-1, pred.shape[-1]),
                    y_qry.reshape(-1),
                )
                if self.kl_weight > 0:
                    chunk_kl = ContextTuner._kl_loss(
                        pred.reshape(-1, pred.shape[-1]),
                        frozen_pred.reshape(-1, frozen_pred.shape[-1]),
                        is_classification=False,
                    )
                    chunk_loss = (
                        1 - self.kl_weight
                    ) * chunk_task + self.kl_weight * chunk_kl
                    total_kl_loss += chunk_kl.item()
                else:
                    chunk_loss = chunk_task
                (chunk_loss / n_pca_chunks).backward()
                total_task_loss += chunk_task.item()

            optimizer.step()
            loss_val = total_task_loss / n_pca_chunks
            task_loss_val = total_task_loss / n_pca_chunks
            kl_val = total_kl_loss / n_pca_chunks

            if (step + 1) % self.log_every_n_steps == 0 or step == 0:
                msg = f"[FineTuned][concat] step {step + 1}/{self.n_steps}  loss={loss_val:.4f}"
                loss_metrics: dict[str, float] = {"train/concat/loss": loss_val}
                if self.kl_weight > 0:
                    msg += f"  task={task_loss_val:.4f}  kl={kl_val:.4f}"
                    loss_metrics["train/concat/task_loss"] = task_loss_val
                    loss_metrics["train/concat/kl_loss"] = kl_val
                log.info(msg)
                self._log_metrics(logger, loss_metrics, step=step + 1)

            # Periodic validation in PCA space
            if (
                self.eval_every_n_steps > 0
                and (step + 1) % self.eval_every_n_steps == 0
            ):
                val_payload = split_payloads.get("val")
                if val_payload is not None:
                    tuner.eval()
                    x_val_t = torch.from_numpy(val_payload["x_query"]).to(device)
                    y_val_true_s = (
                        gene_scaler.transform(val_payload["y_true"])
                        if gene_scaler
                        else val_payload["y_true"]
                    )
                    y_val_pca = gene_pca.transform(y_val_true_s).astype(np.float32)
                    y_val_pca_t = torch.from_numpy(y_val_pca).to(device)

                    x_combined_val = torch.cat([x_train_t, x_val_t], dim=0)
                    y_ctx_val = y_train_pca_t.T.contiguous()
                    pred_chunks = []
                    with torch.no_grad():
                        for ci in range(n_pca_chunks):
                            ps, pe = ci * pca_bs, min((ci + 1) * pca_bs, n_pcs)
                            Xv = x_combined_val.unsqueeze(0).expand(pe - ps, -1, -1)
                            pred_chunks.append(
                                tuner(
                                    Xv,
                                    y_train=y_ctx_val[ps:pe],
                                    use_context_only=self.use_context_only,
                                )
                            )
                    out_val = torch.cat(pred_chunks, dim=0)
                    pred_mean = out_val.mean(dim=-1).T
                    val_mse = ((pred_mean - y_val_pca_t) ** 2).mean().item()
                    val_loss = ContextTuner._pinball_loss(
                        out_val.reshape(-1, out_val.shape[-1]),
                        y_val_pca_t.T.contiguous().reshape(-1),
                    ).item()
                    self._log_metrics(
                        logger,
                        {
                            "val/concat/mse_pca": val_mse,
                            "val/concat/loss": val_loss,
                        },
                        step=step + 1,
                    )
                    log.info(
                        "[FineTuned][concat] step %d val_mse_pca=%.4f val_loss=%.4f",
                        step + 1,
                        val_mse,
                        val_loss,
                    )
                    tuner.train()

        # --- Prediction with shuffler-based ensembling ---
        from tabicl.sklearn.preprocessing import (
            Shuffler,  # type: ignore[import-untyped]
        )

        tuner.eval()
        n_estimators = int(self._tabicl_regressor_config.get("n_estimators", 1))
        feat_shuffle_method = str(
            self._tabicl_regressor_config.get("feat_shuffle_method", "none")
        )
        shuffler = Shuffler(
            n_elements=x_train_t.shape[1],
            method=feat_shuffle_method,
            random_state=int(self._tabicl_regressor_config.get("random_state", 42)),
        )
        patterns = shuffler.shuffle(n_estimators)

        n_genes = gene_matrix.shape[1]
        split_tables: dict[str, dict[str, Any]] = {}
        for split_name in ("val", "test"):
            if split_name not in split_payloads:
                split_tables[split_name] = {
                    "perturbations": [],
                    "predictions": np.zeros((0, n_genes), dtype=np.float32),
                    "mean_predictions": np.zeros((0, n_genes), dtype=np.float32),
                    "variance_predictions": np.zeros((0, n_genes), dtype=np.float32),
                    "true_values": np.zeros((0, n_genes), dtype=np.float32),
                }
                continue
            payload = split_payloads[split_name]
            x_query_t = torch.from_numpy(payload["x_query"]).to(device)
            y_ctx = y_train_pca_t.T.contiguous()

            ensemble_means, ensemble_vars = [], []
            for perm_pattern in patterns:
                perm_t = torch.tensor(perm_pattern, device=device)
                x_combined = torch.cat(
                    [x_train_t[:, perm_t], x_query_t[:, perm_t]], dim=0
                )
                out_chunks_m, out_chunks_v = [], []
                with torch.no_grad():
                    for ci in range(n_pca_chunks):
                        ps, pe = ci * pca_bs, min((ci + 1) * pca_bs, n_pcs)
                        Xb = x_combined.unsqueeze(0).expand(pe - ps, -1, -1)
                        out = tuner(
                            Xb,
                            y_train=y_ctx[ps:pe],
                            use_context_only=self.use_context_only,
                        )
                        out_chunks_m.append(out.mean(dim=-1).cpu().numpy().T)
                        out_chunks_v.append(out.var(dim=-1).cpu().numpy().T)
                ensemble_means.append(np.hstack(out_chunks_m))
                ensemble_vars.append(np.hstack(out_chunks_v))

            mean_pca = np.mean(ensemble_means, axis=0)
            variance_pca = np.mean(ensemble_vars, axis=0) + np.var(
                ensemble_means, axis=0
            )

            # Inverse PCA + scaler to gene space
            mean_gene_s = gene_pca.inverse_transform(mean_pca)
            mean_gene = (
                gene_scaler.inverse_transform(mean_gene_s)
                if gene_scaler
                else mean_gene_s
            )
            components_sq = np.square(gene_pca.components_.astype(np.float32))
            variance_gene_s = variance_pca.astype(np.float32) @ components_sq
            if gene_scaler is not None and hasattr(gene_scaler, "scale_"):
                scale_sq = np.square(gene_scaler.scale_.astype(np.float32))
                variance_gene = variance_gene_s * scale_sq[None, :]
            else:
                variance_gene = variance_gene_s

            split_tables[split_name] = {
                "perturbations": payload["labels"],
                "predictions": mean_gene.astype(np.float32),
                "mean_predictions": mean_gene.astype(np.float32),
                "variance_predictions": np.clip(
                    variance_gene.astype(np.float32), a_min=0.0, a_max=None
                ),
                "true_values": payload["y_true"].astype(np.float32),
            }
            log.info(
                "[FineTuned][concat][%s] complete: n_perturbations=%d",
                split_name,
                len(payload["labels"]),
            )

        elapsed = time.perf_counter() - concat_start
        if self.log_timing:
            log.info("[FineTuned][concat] elapsed %.1fs", elapsed)
        return split_tables

    # ------------------------------------------------------------------
    # Main fit (data loading, modality loop, fusion, evaluation)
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
        """Fine-tune TabICL and write artifacts/metrics to ``output_dir``."""
        del data_path, perturbation_key, context_key, train_ratio, val_ratio, test_ratio
        del n_cells, counts_layer, max_epochs, accelerator, devices
        del save_representations
        fit_start = time.perf_counter()

        if not self.modality_pickle_paths:
            raise ValueError(
                "modality_pickle_paths must contain at least one modality."
            )
        if datamodule is None:
            raise ValueError("TabICLFineTunedModel requires an external datamodule.")
        if hasattr(datamodule, "setup"):
            log.info("[FineTuned] Running datamodule.setup()...")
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
            fold_splits=fold_splits, strict=self.strict_split_checks
        )

        log.info(
            "[FineTuned] Starting fit: fold=%d, modalities=%d, x_pca=%d, y_pca=%d, "
            "n_context_tokens=%d, n_steps=%d, kl_weight=%.3f, concat=%s",
            fold_id,
            len(self.modality_pickle_paths),
            self.x_pca_n_components,
            self.y_pca_n_components,
            self.n_context_tokens,
            self.n_steps,
            self.kl_weight,
            self.concat_modality_features,
        )
        if self.log_device_info:
            cuda_available = torch.cuda.is_available()
            log.info(
                "[FineTuned] Device: cuda_available=%s cuda_device_count=%d",
                cuda_available,
                torch.cuda.device_count() if cuda_available else 0,
            )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        adata = self._prepare_adata_from_datamodule(datamodule=datamodule)
        log.info(
            "[FineTuned] Loaded AnnData: n_obs=%d n_vars=%d", adata.n_obs, adata.n_vars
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
            "[FineTuned] Built RNA logFC: n_perturbations=%d n_genes=%d",
            gene_matrix.shape[0],
            gene_matrix.shape[1],
        )

        # --- Fitting ---
        modality_results: dict[str, dict[str, Any]] = {}
        dropped_modalities: dict[str, str] = {}
        modality_weights: dict[str, dict[str, float]] = {}

        if self.concat_modality_features:
            # --- Concatenated per-modality features mode ---
            log.info("[FineTuned] Using concatenated modality features mode")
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
            fused = self._fit_concatenated(
                feature_maps=feature_maps,
                fold_splits=fold_splits,
                gene_index=gene_index,
                gene_matrix=gene_matrix,
                logger=logger,
            )
        else:
            # --- Per-modality independent fitting + fusion ---
            for modality_name, pkl_path in self.modality_pickle_paths.items():
                log.info(
                    "[FineTuned] Starting modality '%s' from %s",
                    modality_name,
                    pkl_path,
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
                        logger=logger,
                    )
                    modality_results[modality_name] = {
                        "path": str(pkl_path),
                        "available_perturbations": fit_out["available_perturbations"],
                        "split_counts": fit_out["split_counts"],
                        "x_pca_requested_components": fit_out[
                            "x_pca_requested_components"
                        ],
                        "x_pca_effective_components": fit_out[
                            "x_pca_effective_components"
                        ],
                        "x_pca_padding_applied": fit_out["x_pca_padding_applied"],
                        "y_pca_requested_components": fit_out[
                            "y_pca_requested_components"
                        ],
                        "y_pca_effective_components": fit_out[
                            "y_pca_effective_components"
                        ],
                        "val": fit_out["split_tables"]["val"],
                        "test": fit_out["split_tables"]["test"],
                    }
                except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
                    dropped_modalities[modality_name] = str(exc)
                    log.warning("Skipping modality '%s': %s", modality_name, exc)

            if not modality_results:
                raise ValueError("All modalities failed; nothing to fit.")
            if dropped_modalities:
                log.warning("[FineTuned] Dropped modalities: %s", dropped_modalities)
            log.info(
                "[FineTuned] Completed fitting for %d modalities", len(modality_results)
            )

            # --- Fusion ---
            if self.fusion_weighting_mode == "none":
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
            else:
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
            "[FineTuned] Fused predictions: val=%d test=%d",
            len(fused["val"]["perturbations"]),
            len(fused["test"]["perturbations"]),
        )

        # --- Validation ---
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

        # --- PRESAGE evaluation ---
        dataset_name = str(getattr(datamodule, "dataset", "presage"))
        deg_cache_dir = self.degs_cache_dir or (logs_dir / "tabicl_finetuned_degs")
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
        log.info("[FineTuned] Running PRESAGE evaluation on fused predictions...")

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
        log.info("[FineTuned] Fused val summary: %s", val_summary)
        log.info("[FineTuned] Fused test summary: %s", test_summary)

        # --- Per-modality evaluation ---
        eval_out_per_modality: dict[str, dict[str, Any]] = {}
        for modality_name, modality_result in modality_results.items():
            mod_val = modality_result["val"]
            mod_test = modality_result["test"]
            val_perts = np.asarray(mod_val["perturbations"], dtype=object)
            test_perts = np.asarray(mod_test["perturbations"], dtype=object)
            if val_perts.size == 0 and test_perts.size == 0:
                continue
            mod_eval: dict[str, Any] = {}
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
                    preds=np.asarray(mod_test["mean_predictions"], dtype=np.float32),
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
            log.info("[FineTuned] '%s' val: %s", modality_name, mod_eval["val_summary"])
            log.info(
                "[FineTuned] '%s' test: %s", modality_name, mod_eval["test_summary"]
            )

        # --- Logger payloads ---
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
        for modality_name_w, modality_stats in modality_weights.items():
            metric_key = self._sanitize_metric_key(modality_name_w)
            rank_weight = modality_stats.get("rank_weight")
            if isinstance(rank_weight, (int, float)):
                weight_log[f"weights/{metric_key}"] = float(rank_weight)
        if val_log:
            self._log_metrics(logger, val_log, step=0)
        if test_log:
            self._log_metrics(logger, test_log, step=0)
        if weight_log:
            self._log_metrics(logger, weight_log, step=0)

        # --- JSON metric files ---
        val_metrics_path = logs_dir / "tabicl_finetuned_val_metrics.json"
        test_metrics_path = logs_dir / "tabicl_finetuned_test_metrics.json"
        weights_path: Path | None = None
        val_metrics_path.write_text(
            json.dumps(
                _to_json_safe(
                    {
                        "summary": val_summary,
                        "raw": val_raw,
                        "per_modality": {
                            mn: {
                                "summary": me.get("val_summary", {}),
                                "raw": me.get("val_raw", {}),
                            }
                            for mn, me in eval_out_per_modality.items()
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
                            mn: {
                                "summary": me.get("test_summary", {}),
                                "raw": me.get("test_raw", {}),
                            }
                            for mn, me in eval_out_per_modality.items()
                        },
                    }
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        if self.fusion_weighting_mode != "none":
            weights_path = logs_dir / "tabicl_finetuned_modality_weights.json"
            weights_path.write_text(
                json.dumps(
                    _to_json_safe(
                        {
                            "fusion_weighting_mode": self.fusion_weighting_mode,
                            "uncertainty_weight_epsilon": self.uncertainty_weight_epsilon,
                            "weights": modality_weights,
                        }
                    ),
                    indent=2,
                ),
                encoding="utf-8",
            )

        if not self.log_raw_eval_metrics:
            val_raw = {k: float(v) for k, v in val_raw.items()}
            test_raw = {k: float(v) for k, v in test_raw.items()}

        # --- Pickle artifact ---
        artifact_path = output_dir / "tabicl_finetuned_artifact.pkl"
        metadata = {
            "fold_id": fold_id,
            "split_json_path": str(split_json_path),
            "modality_pickle_paths": self.modality_pickle_paths,
            "dropped_modalities": dropped_modalities,
            "fusion_weighting_mode": self.fusion_weighting_mode,
            "concat_modality_features": self.concat_modality_features,
            "n_context_tokens": self.n_context_tokens,
            "n_steps": self.n_steps,
            "tuning_lr": self.tuning_lr,
            "kl_weight": self.kl_weight,
            "x_pca_n_components": self.x_pca_n_components,
            "y_pca_n_components": self.y_pca_n_components,
            "n_genes": int(gene_matrix.shape[1]),
            "gene_names": gene_names,
            "fused_counts": {
                split: len(fused[split]["perturbations"]) for split in ("val", "test")
            },
        }
        payload = {
            "metadata": metadata,
            "modalities": modality_results,
            "fused": fused,
            "uncertainty_weights": modality_weights,
            "evaluation": {
                "val": {"summary": val_summary, "raw": val_raw},
                "test": {"summary": test_summary, "raw": test_raw},
            },
            "per_modality_evaluation": {
                mod_name: {
                    "val": {
                        "summary": me.get("val_summary", {}),
                        "raw": me.get("val_raw", {}),
                    },
                    "test": {
                        "summary": me.get("test_summary", {}),
                        "raw": me.get("test_raw", {}),
                    },
                }
                for mod_name, me in eval_out_per_modality.items()
            },
        }
        with artifact_path.open("wb") as f:
            pickle.dump(payload, f)
        log.info("[FineTuned] Saved artifact to %s", artifact_path)

        self._last_run_payload = {
            "artifact_path": str(artifact_path),
            "val_metrics_path": str(val_metrics_path),
            "test_metrics_path": str(test_metrics_path),
            "weights_path": str(weights_path) if weights_path else None,
            "fusion_weighting_mode": self.fusion_weighting_mode,
            "val_summary": val_summary,
            "test_summary": test_summary,
            "per_modality_val_summary": {
                mn: me.get("val_summary", {})
                for mn, me in eval_out_per_modality.items()
            },
            "per_modality_test_summary": {
                mn: me.get("test_summary", {})
                for mn, me in eval_out_per_modality.items()
            },
        }
        if self.log_timing:
            total_elapsed = time.perf_counter() - fit_start
            log.info("[FineTuned] Total fit elapsed %.1fs", total_elapsed)
        return {
            "artifact_path": str(artifact_path),
            "fold_id": fold_id,
            "presage_val_metrics": val_summary,
            "presage_test_metrics": test_summary,
            "presage_val_metrics_file": str(val_metrics_path),
            "presage_test_metrics_file": str(test_metrics_path),
            "tabicl_weights_file": str(weights_path) if weights_path else None,
            "fusion_weighting_mode": self.fusion_weighting_mode,
            "per_modality_presage_val_metrics": {
                mn: me.get("val_summary", {})
                for mn, me in eval_out_per_modality.items()
            },
            "per_modality_presage_test_metrics": {
                mn: me.get("test_summary", {})
                for mn, me in eval_out_per_modality.items()
            },
        }

    # ------------------------------------------------------------------
    # BaseModel interface stubs
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Return the input unchanged as both output and embedding."""
        del kwargs
        return {"output": x, "embedding": x}

    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Return the input embedding unchanged."""
        del kwargs
        return x

    def compute_loss(
        self, batch: dict[str, torch.Tensor], training: bool = True
    ) -> dict[str, torch.Tensor]:
        """Return the precomputed loss carried in ``batch`` (else zero)."""
        del training
        return {"loss": batch["loss"] if "loss" in batch else torch.tensor(0.0)}

    def save_checkpoint(self, dir_path: str | Path, overwrite: bool = True) -> None:
        """Persist the last-run payload as JSON to ``dir_path``."""
        dir_path = Path(dir_path)
        if dir_path.exists() and not overwrite:
            raise FileExistsError(f"Checkpoint path exists: {dir_path}")
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "model": "TabICLFineTunedModel",
            "last_run_payload": self._last_run_payload,
        }
        dir_path.write_text(
            json.dumps(_to_json_safe(state), indent=2), encoding="utf-8"
        )

    def load_checkpoint(self, dir_path: str | Path, adata: ad.AnnData) -> None:
        """Load the last-run payload from the JSON checkpoint at ``dir_path``."""
        del adata
        dir_path = Path(dir_path)
        if not dir_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {dir_path}")
        payload = json.loads(dir_path.read_text(encoding="utf-8"))
        self._last_run_payload = payload.get("last_run_payload")
