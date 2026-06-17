"""PRESAGE wrapper for transcriptomics modeling in pfn_perturbation."""

from __future__ import annotations

import gc
import importlib.util
import json
import logging
import os
import random
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import pytorch_lightning as pl
import scanpy as sc
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

from pfn_perturbation.evaluation import (
    PresageEvaluatorWrapper,
    compute_or_load_presage_degs,
)
from pfn_perturbation.models.base import BaseModel
from pfn_perturbation.utils import (
    load_split_json,
    normalize_perturbation_label,
    to_dense_float32,
)

log = logging.getLogger(__name__)


class _LocalPresageDataModule(pl.LightningDataModule):
    """Minimal data container exposing attributes PRESAGE expects."""

    def __init__(
        self,
        train_dataset: Any,
        val_dataset: Any,
        test_dataset: Any,
        split_path: str,
        batch_size: int,
        perturb_field: str,
        control_key: str,
        seed: int,
    ) -> None:
        super().__init__()
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.split_path = split_path
        self.batch_size = batch_size
        self.perturb_field = perturb_field
        self.control_key = control_key
        self.seed = str(seed)
        self.X_train_pca = None

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=True
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset, batch_size=self.batch_size, shuffle=False, drop_last=False
        )


class _PresageLitWrapper(pl.LightningModule):
    """Thin Lightning wrapper around the PRESAGE nn.Module for Trainer integration."""

    def __init__(
        self, presage_model: torch.nn.Module, learning_rate: float, weight_decay: float
    ) -> None:
        super().__init__()
        self.model = presage_model
        self.lr = learning_rate
        self.wd = weight_decay

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        pred, tensor, _ = self.model(batch["inds"], batch["cov"])
        loss = self.model.compute_loss(pred, batch["expr"], tensor)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        pred, tensor, _ = self.model(batch["inds"], batch["cov"])
        loss = self.model.compute_loss(pred, batch["expr"], tensor)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.wd
        )


class _LocalScPerturbData(Dataset):
    """Local copy of PRESAGE pseudobulk target construction."""

    def __init__(
        self,
        adata: ad.AnnData,
        dataset_name: str = "presage",
        perturb_field: str = "perturbation",
        control_key: str = "control",
        use_pseudobulk: bool = True,
        z_score: bool = False,
        batch_column: str = "Batch",
        shift_pseudobulk_datasets: tuple[str, ...] = (),
    ) -> None:
        self.adata = adata
        self.dataset_name = str(dataset_name)
        self.perturb_field = perturb_field
        self.control_key = control_key
        self.batch_column = batch_column
        self.shift_pseudobulk_datasets = tuple(shift_pseudobulk_datasets)
        self.var_names = adata.var_names.astype(str)

        ctrl_idx = adata.obs[perturb_field].astype(str) == control_key
        self.controls = adata[ctrl_idx]
        self.perturbs = adata[~ctrl_idx]

        if self.controls.n_obs == 0:
            raise ValueError(
                f"No control cells found for control_key='{control_key}' in '{perturb_field}'."
            )

        perturb_keys, X, centered = self._build_targets(
            use_pseudobulk=use_pseudobulk,
            perturb_field=perturb_field,
        )
        control_mean, control_std = self._compute_control_stats(
            need_mean=(not centered),
            need_std=bool(z_score),
        )
        if centered:
            self.X = X.astype(np.float32)
        else:
            if control_mean is None:
                raise ValueError("Control mean is required for non-centered targets.")
            self.X = (X - control_mean).astype(np.float32)
        # PRESAGE expects a dense 2D (n_samples, n_genes) matrix.
        self.X = self._ensure_2d_float32(self.X)
        if z_score:
            if control_std is None:
                raise ValueError("Control std is required when z_score=True.")
            denom = control_std.copy()
            denom[denom == 0] = 1.0
            self.X = np.divide(self.X, denom).astype(np.float32)
            np.clip(self.X, a_min=-10.0, a_max=10.0, out=self.X)

        self.control_mean = control_mean
        self.control_std = control_std
        self.n_ntc = int(self.controls.n_obs)
        self.perturb_keys = perturb_keys

        if len(self.perturb_keys) > 0:
            self.indmtx = np.vstack(
                [self._pert_to_ind(key) for key in self.perturb_keys]
            ).astype(np.float32)
        else:
            self.indmtx = np.zeros((0, len(self.var_names)), dtype=np.float32)

        not_observed = self.indmtx.sum(axis=1) == 0
        if np.any(not_observed):
            not_observed_keys = set(self.perturb_keys[not_observed].tolist())
            log.warning(
                "Data contain perturbations for %s genes with no measured mRNA: %s. "
                "Dropping from PRESAGE targets.",
                len(not_observed_keys),
                not_observed_keys,
            )
            observed = ~not_observed
            self.X = self.X[observed]
            self.perturb_keys = self.perturb_keys[observed]
            self.indmtx = self.indmtx[observed]

        self.covmtx = np.zeros((self.indmtx.shape[0], 0), dtype=np.float32)

    def _compute_control_stats(
        self,
        need_mean: bool,
        need_std: bool,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not need_mean and not need_std:
            return None, None
        control_matrix = self._to_dense_array(self.controls.X)
        control_mean = (
            np.mean(control_matrix, axis=0, keepdims=True).astype(np.float32)
            if need_mean
            else None
        )
        control_std = (
            np.std(control_matrix, axis=0, keepdims=True).astype(np.float32)
            if need_std
            else None
        )
        return control_mean, control_std

    def _build_targets(
        self,
        use_pseudobulk: bool,
        perturb_field: str,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        if not use_pseudobulk:
            X = self._to_dense_array(self.perturbs.X)
            perturb_keys = self.perturbs.obs[perturb_field].astype(str).to_numpy()
            return perturb_keys, X, False

        shift_datasets = {x.lower() for x in self.shift_pseudobulk_datasets}
        if self.dataset_name.lower() in shift_datasets:
            perturb_keys, X = self._compute_batch_shift_pseudobulk(
                adata=self.adata,
                perturb_field=perturb_field,
                batch_field=self.batch_column,
                control_key=self.control_key,
            )
            return perturb_keys, X, True

        perturb_keys, X = self._compute_pseudobulk(self.perturbs, perturb_field)
        return perturb_keys, X, False

    @staticmethod
    def _to_dense_array(matrix: Any) -> np.ndarray:
        return to_dense_float32(matrix)

    @staticmethod
    def _ensure_2d_float32(matrix: Any) -> np.ndarray:
        """Convert matrix-like output into a dense 2D float32 array."""
        return to_dense_float32(matrix, ensure_2d=True)

    @staticmethod
    def _compute_pseudobulk(
        adata: ad.AnnData, condition_field: str
    ) -> tuple[np.ndarray, np.ndarray]:
        pseudobulk = sc.get.aggregate(adata, by=condition_field, func="mean")
        unique_labels = pseudobulk.obs_names.to_numpy().astype(str)
        if "mean" in pseudobulk.layers:
            pseudo = _LocalScPerturbData._ensure_2d_float32(pseudobulk.layers["mean"])
        else:
            pseudo = _LocalScPerturbData._ensure_2d_float32(pseudobulk.X)
        return unique_labels, pseudo.astype(np.float32)

    @staticmethod
    def _compute_batch_shift_pseudobulk(
        adata: ad.AnnData,
        perturb_field: str,
        batch_field: str,
        control_key: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        if batch_field not in adata.obs:
            raise KeyError(
                f"Batch column '{batch_field}' missing for batch-shift pseudobulk."
            )

        pseudobulk = sc.get.aggregate(
            adata,
            by=[perturb_field, batch_field],
            func=["sum", "count_nonzero"],
        )
        if "sum" in pseudobulk.layers:
            pseudobulk.X = _LocalScPerturbData._to_dense_array(pseudobulk.layers["sum"])
        if pseudobulk.X.max() > 1000:
            sc.pp.normalize_total(pseudobulk, inplace=True)
            sc.pp.log1p(pseudobulk)

        pert_pseudobulk = pseudobulk[
            pseudobulk.obs[perturb_field].astype(str) != control_key
        ].copy()
        control_pseudobulk = pseudobulk[
            pseudobulk.obs[perturb_field].astype(str) == control_key
        ].copy()
        if pert_pseudobulk.n_obs == 0:
            raise ValueError(
                "Batch-shift pseudobulk produced no perturbation profiles."
            )

        # Mirror notebook behavior: subtract batch-matched control pseudobulk first.
        for batch in pert_pseudobulk.obs[batch_field].astype(str).unique():
            batch_mask = (
                pert_pseudobulk.obs[batch_field].astype(str) == batch
            ).to_numpy()
            control_batch = control_pseudobulk[
                control_pseudobulk.obs[batch_field].astype(str) == batch
            ]
            if control_batch.n_obs == 0:
                log.warning(
                    "No control cells for batch '%s'; skipping batch-shift correction.",
                    batch,
                )
                continue
            pert_block = _LocalScPerturbData._to_dense_array(
                pert_pseudobulk.X[batch_mask]
            )
            ctrl_block = _LocalScPerturbData._to_dense_array(control_batch.X)
            pert_pseudobulk.X[batch_mask] = pert_block - ctrl_block

        adata_logfc = sc.get.aggregate(
            pert_pseudobulk,
            by=[perturb_field],
            func=["mean"],
        )
        if "mean" in adata_logfc.layers:
            adata_logfc.X = _LocalScPerturbData._ensure_2d_float32(
                adata_logfc.layers["mean"]
            )

        perturb_keys = adata_logfc.obs_names.to_numpy().astype(str)
        pseudo = _LocalScPerturbData._ensure_2d_float32(adata_logfc.X).astype(
            np.float32
        )
        return perturb_keys, pseudo

    def _pert_to_ind(self, pert: str) -> np.ndarray:
        return self.var_names.isin(pert.split("_"))

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "inds": torch.tensor(self.indmtx[i], dtype=torch.float32),
            "expr": torch.tensor(self.X[i], dtype=torch.float32),
            "cov": torch.tensor(self.covmtx[i], dtype=torch.float32),
        }


class PRESAGEModel(BaseModel):
    """External PRESAGE integration using fixed external split JSON."""

    def __init__(
        self,
        modality: str = "transcriptomics",
        presage_repo_path: str | None = None,
        presage_data_root: str | None = None,
        split_json_path: str | None = None,
        split_id: int = 0,
        control_label: str = "NTC",
        perturbation_key: str = "perturbation",
        batch_size: int = 128,
        max_epochs: int = 50,
        accelerator: str = "auto",
        devices: str = "auto",
        log_every_n_steps: int = 20,
        learning_rate: float = 2.4e-3,
        weight_decay: float = 1e-15,
        pathway_files: str = "",
        embedding_files: str = "None",
        modality_pickle_paths: Mapping[str, Any] | None = None,
        n_nmf_embedding: int = 128,
        node2vec_walk_length: int = 100,
        node2vec_context_size: int = 5,
        node2vec_walks_per_node: int = 3,
        node2vec_num_negative_samples: int = 3,
        node2vec_p: float = 1.0,
        node2vec_q: float = 2.0,
        node2vec_batchsize: int = 32,
        dim_red_alg: str = "Node2Vec",
        pathway_weight_type: str = "gat",
        pathway_item_hidden_size: int = 128,
        pathway_item_nlayers: int = 2,
        item_hidden_size: int = 512,
        item_nlayers: int = 0,
        pool_nlayers: int = 2,
        softmax_temperature: float = 0.1,
        gat_weight: float = 0.85,
        batch_norm: bool = True,
        pca_dim: int | None = None,
        use_pseudobulk: bool = True,
        z_score: bool = False,
        pseudobulk_batch_column: str = "Batch",
        shift_pseudobulk_datasets: tuple[str, ...] = (),
        degs_cache_dir: str | None = None,
        log_raw_eval_metrics: bool = False,
        pct_train: float = 1.0,
        pct_train_seed: int = 42,
    ) -> None:
        super().__init__(modality=modality)
        repo_path_raw = presage_repo_path or os.environ.get("PRESAGE_REPO_PATH")
        data_root_raw = presage_data_root or os.environ.get("PRESAGE_DATA_ROOT")
        split_path_raw = split_json_path or os.environ.get("PRESAGE_SPLIT_JSON_PATH")
        self.presage_repo_path = Path(repo_path_raw) if repo_path_raw else None
        self.presage_data_root = Path(data_root_raw) if data_root_raw else None
        self.split_json_path = Path(split_path_raw) if split_path_raw else None
        self.split_id = split_id
        self.control_label = control_label
        self.perturbation_key = perturbation_key
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.accelerator = accelerator
        self.devices = devices
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.pathway_files = pathway_files
        self.embedding_files = embedding_files
        self.modality_pickle_paths = self._coerce_modality_mapping(
            modality_pickle_paths
        )
        self.n_nmf_embedding = n_nmf_embedding
        self.node2vec_walk_length = node2vec_walk_length
        self.node2vec_context_size = node2vec_context_size
        self.node2vec_walks_per_node = node2vec_walks_per_node
        self.node2vec_num_negative_samples = node2vec_num_negative_samples
        self.node2vec_p = node2vec_p
        self.node2vec_q = node2vec_q
        self.node2vec_batchsize = node2vec_batchsize
        self.dim_red_alg = dim_red_alg
        self.pathway_weight_type = pathway_weight_type
        self.pathway_item_hidden_size = pathway_item_hidden_size
        self.pathway_item_nlayers = pathway_item_nlayers
        self.item_hidden_size = item_hidden_size
        self.item_nlayers = item_nlayers
        self.pool_nlayers = pool_nlayers
        self.softmax_temperature = softmax_temperature
        self.gat_weight = gat_weight
        self.batch_norm = batch_norm
        self.pca_dim = pca_dim
        self.use_pseudobulk = use_pseudobulk
        self.z_score = z_score
        self.pseudobulk_batch_column = pseudobulk_batch_column
        self.shift_pseudobulk_datasets = tuple(shift_pseudobulk_datasets)
        self.degs_cache_dir = (
            Path(degs_cache_dir) if degs_cache_dir not in (None, "None", "") else None
        )
        self.log_raw_eval_metrics = bool(log_raw_eval_metrics)
        self.pct_train = float(pct_train)
        self.pct_train_seed = int(pct_train_seed)

        self._presage_model: Any | None = None
        self._local_dm: _LocalPresageDataModule | None = None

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
    def _load_module(module_path: Path, module_name: str) -> Any:
        spec = importlib.util.spec_from_file_location(module_name, str(module_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module from {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _check_dependencies(self) -> None:
        if self.presage_repo_path is None:
            raise ValueError(
                "Missing PRESAGE repo path. Set `model.presage_repo_path` or "
                "export `PRESAGE_REPO_PATH`."
            )
        if not self.presage_repo_path.exists():
            raise FileNotFoundError(f"PRESAGE repo not found: {self.presage_repo_path}")

    def _resolve_pathway_file(self) -> str:
        if self.modality_pickle_paths:
            tmp = tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".txt",
                delete=False,
                prefix="presage_pathways_",
            )
            for path in self.modality_pickle_paths.values():
                tmp.write(path + "\n")
            tmp.close()
            return tmp.name
        if self.pathway_files:
            return self.pathway_files
        default_path = (
            self.presage_repo_path
            / "sample_files"
            / "prior_files"
            / "sample.knowledge_experimental.txt"
        )
        if not default_path.exists():
            raise FileNotFoundError(
                "PRESAGE pathway file not found. Set `model.pathway_files` explicitly."
            )
        return str(default_path)

    def _resolve_eval_aux_files(self, dataset_name: str, seed: int) -> dict[str, str]:
        """Resolve optional evaluator auxiliary files from the PRESAGE data tree."""
        if self.presage_data_root is None:
            return {
                "geneset_file": "None",
                "perturbation_cluster_file": "None",
                "ncells_per_perturbation_file": "None",
            }
        base = self.presage_data_root / dataset_name
        files = {
            "geneset_file": base / "virtual.screen.genesets.json",
            "perturbation_cluster_file": base / "eval.stratification.clusters.json",
            "ncells_per_perturbation_file": base
            / f"ncells_per_perturbation_seed_{seed}.json",
        }
        return {
            key: str(path) if path.exists() else "None" for key, path in files.items()
        }

    def _normalize_perturbation(self, x: str) -> str:
        return normalize_perturbation_label(x, self.control_label)

    def _load_fold_splits(
        self, split_id: int, split_json_path: Path | None = None
    ) -> dict[str, list[str]]:
        active_split_path = split_json_path or self.split_json_path
        if active_split_path is None:
            raise ValueError(
                "Split json path must be provided via model or datamodule."
            )
        return load_split_json(active_split_path, split_id=split_id)

    def _prepare_adata_from_datamodule(self, datamodule: Any) -> ad.AnnData:
        if getattr(datamodule, "adata_rna", None) is not None:
            adata = datamodule.adata_rna.copy()
        elif getattr(datamodule, "rna_zarr_path", None):
            adata = ad.read_zarr(datamodule.rna_zarr_path)
        else:
            raise ValueError(
                "Datamodule must expose `adata_rna` or `rna_zarr_path` for PRESAGE."
            )
        perturbation_col = getattr(
            datamodule, "perturbation_col", self.perturbation_key
        )
        if perturbation_col not in adata.obs:
            raise KeyError(
                f"Missing perturbation column '{perturbation_col}' in AnnData."
            )
        adata.obs[self.perturbation_key] = (
            adata.obs[perturbation_col].astype(str).map(self._normalize_perturbation)
        )
        if self.control_label not in set(adata.obs[self.perturbation_key].tolist()):
            raise ValueError(
                f"Control label '{self.control_label}' missing in datamodule-provided AnnData."
            )
        return adata

    def _subset_for_split(
        self, adata: ad.AnnData, split_perts: list[str], control_label: str
    ) -> ad.AnnData:
        split_set = {self._normalize_perturbation(p) for p in split_perts}
        split_set.discard(control_label)
        mask = adata.obs[self.perturbation_key].isin(split_set | {control_label})
        out = adata[mask].copy()
        if out.n_obs == 0:
            raise ValueError("Selected split produced an empty AnnData subset.")
        return out

    def _build_local_dm(
        self,
        adata: ad.AnnData,
        fold_splits: dict[str, list[str]],
        split_id: int,
        dataset_name: str,
    ) -> _LocalPresageDataModule:
        train_adata = self._subset_for_split(
            adata, fold_splits["train"], self.control_label
        )
        val_adata = self._subset_for_split(
            adata, fold_splits["val"], self.control_label
        )
        test_adata = self._subset_for_split(
            adata, fold_splits["test"], self.control_label
        )

        train_dataset = _LocalScPerturbData(
            train_adata,
            dataset_name=dataset_name,
            perturb_field=self.perturbation_key,
            control_key=self.control_label,
            use_pseudobulk=self.use_pseudobulk,
            z_score=self.z_score,
            batch_column=self.pseudobulk_batch_column,
            shift_pseudobulk_datasets=self.shift_pseudobulk_datasets,
        )
        # Upstream PRESAGE embeddings compute np.mean over train_dataset.adata.X and
        # require dense 2D arrays at that stage.
        train_dataset.adata.X = _LocalScPerturbData._ensure_2d_float32(
            train_dataset.adata.X
        )
        val_dataset = _LocalScPerturbData(
            val_adata,
            dataset_name=dataset_name,
            perturb_field=self.perturbation_key,
            control_key=self.control_label,
            use_pseudobulk=self.use_pseudobulk,
            z_score=self.z_score,
            batch_column=self.pseudobulk_batch_column,
            shift_pseudobulk_datasets=self.shift_pseudobulk_datasets,
        )
        test_dataset = _LocalScPerturbData(
            test_adata,
            dataset_name=dataset_name,
            perturb_field=self.perturbation_key,
            control_key=self.control_label,
            use_pseudobulk=self.use_pseudobulk,
            z_score=self.z_score,
            batch_column=self.pseudobulk_batch_column,
            shift_pseudobulk_datasets=self.shift_pseudobulk_datasets,
        )
        return _LocalPresageDataModule(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            split_path=f"external_fold_{split_id}.json",
            batch_size=self.batch_size,
            perturb_field=self.perturbation_key,
            control_key=self.control_label,
            seed=split_id,
        )

    def _presage_config(self, dataset_name: str) -> dict[str, Any]:
        return {
            "added_singles_loss_scale": 1.0,
            "input_preparation": "prep_gene_embeddings",
            "n_nmf_embedding": self.n_nmf_embedding,
            "pca_dim": self.pca_dim,
            "learnable_gene_embedding": False,
            "softmax_temperature": self.softmax_temperature,
            "item_hidden_size": self.item_hidden_size,
            "item_nlayers": self.item_nlayers,
            "pathway_item_hidden_size": self.pathway_item_hidden_size,
            "pathway_item_nlayers": self.pathway_item_nlayers,
            "batch_norm": self.batch_norm,
            "pathway_weight_type": self.pathway_weight_type,
            "pool_nlayers": self.pool_nlayers,
            "gat_weight": self.gat_weight,
            "pathway_files": self._resolve_pathway_file(),
            "embedding_files": self.embedding_files,
            "dim_red_alg": self.dim_red_alg,
            "gex_coexpression_style": "coexpression",
            "n_neigh_prune": "5",
            "min_cos": -1.0,
            "min_genes_per_kg": 10,
            "source": "pfn_perturbation",
            "dataset": dataset_name,
            "node2vec_walk_length": self.node2vec_walk_length,
            "node2vec_context_size": self.node2vec_context_size,
            "node2vec_walks_per_node": self.node2vec_walks_per_node,
            "node2vec_num_negative_samples": self.node2vec_num_negative_samples,
            "node2vec_p": self.node2vec_p,
            "node2vec_q": self.node2vec_q,
            "node2vec_batchsize": self.node2vec_batchsize,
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
        save_representations: bool = True,
        datamodule: Any | None = None,
    ) -> dict[str, Any]:
        """Train PRESAGE and persist artifacts/metrics under ``output_dir``."""
        del (
            data_path,
            context_key,
            train_ratio,
            val_ratio,
            test_ratio,
            n_cells,
            counts_layer,
        )
        del accelerator, devices, perturbation_key
        self._check_dependencies()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        representation_dir = output_dir / "representations"
        representation_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        summary_path = logs_dir / "presage_train_summary.json"

        if datamodule is None:
            raise ValueError("PRESAGEModel currently requires an external datamodule.")

        if hasattr(datamodule, "setup"):
            datamodule.setup()

        fold_id = int(getattr(datamodule, "split_id", self.split_id))
        split_json_path_raw = getattr(
            datamodule, "split_json_path", str(self.split_json_path)
        )
        split_json_path = Path(str(split_json_path_raw))
        dataset_name = str(getattr(datamodule, "dataset", "presage"))
        adata = self._prepare_adata_from_datamodule(datamodule)
        fold_splits = self._load_fold_splits(fold_id, split_json_path=split_json_path)
        if self.pct_train < 1.0:
            rng = np.random.RandomState(self.pct_train_seed)
            train_all = fold_splits["train"]
            n_keep = max(1, int(len(train_all) * self.pct_train))
            fold_splits["train"] = sorted(
                rng.choice(train_all, size=n_keep, replace=False)
            )
            log.info(
                "[PRESAGE] pct_train=%.2f: subsampled %d -> %d train perturbations",
                self.pct_train,
                len(train_all),
                len(fold_splits["train"]),
            )
        local_dm = self._build_local_dm(
            adata=adata,
            fold_splits=fold_splits,
            split_id=fold_id,
            dataset_name=dataset_name,
        )
        self._local_dm = local_dm

        presage_mod = self._load_module(
            self.presage_repo_path / "src" / "presage.py",
            "presage_model_src",
        )
        presage_cls = presage_mod.PRESAGE

        original_cwd = Path.cwd()
        os.chdir(self.presage_repo_path)
        try:
            self._presage_model = presage_cls(
                self._presage_config(dataset_name=dataset_name),
                local_dm,
                input_dimension=0,
                output_dimension=local_dm.train_dataset.X.shape[1],
            )

            model = self._presage_model
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            n_epochs = int(max_epochs or self.max_epochs)

            lit_model = _PresageLitWrapper(model, self.learning_rate, self.weight_decay)

            best_ckpt_path = output_dir / "best_checkpoint.ckpt"

            if best_ckpt_path.exists():
                # Skip training — load existing best checkpoint and run evaluation.
                log.info(
                    "Found existing checkpoint, skipping training: %s", best_ckpt_path
                )
                best_ckpt = torch.load(str(best_ckpt_path), map_location=device)
                lit_model.load_state_dict(best_ckpt["state_dict"])
                global_step = best_ckpt.get("global_step", 0)
                cb_state = best_ckpt.get("callbacks", {}).get(
                    "ModelCheckpoint{'monitor': 'val/loss', 'mode': 'min', 'every_n_train_steps': 0, 'every_n_epochs': 1, 'train_time_interval': None}",
                    {},
                )
                best_val_loss = cb_state.get("best_model_score")
                if best_val_loss is not None:
                    best_val_loss = float(best_val_loss)
                best_checkpoint_path = str(best_ckpt_path)
            else:
                checkpoint_cb = ModelCheckpoint(
                    monitor="val/loss",
                    mode="min",
                    save_top_k=1,
                    dirpath=str(output_dir),
                    filename="best_checkpoint",
                )

                trainer = pl.Trainer(
                    max_epochs=n_epochs,
                    callbacks=[checkpoint_cb],
                    accelerator="auto",
                    logger=logger if logger is not None else False,
                    log_every_n_steps=self.log_every_n_steps,
                    enable_progress_bar=True,
                )
                trainer.fit(lit_model, datamodule=local_dm)

                # Restore best model weights (avoids using a spiked final epoch).
                if checkpoint_cb.best_model_path:
                    best_ckpt = torch.load(
                        checkpoint_cb.best_model_path, map_location=device
                    )
                    lit_model.load_state_dict(best_ckpt["state_dict"])
                    log.info(
                        "Restored best model (val/loss=%.6f, path=%s)",
                        checkpoint_cb.best_model_score,
                        checkpoint_cb.best_model_path,
                    )
                else:
                    log.warning("No best checkpoint found; using final epoch weights.")

                global_step = trainer.global_step
                best_val_loss = (
                    float(checkpoint_cb.best_model_score)
                    if checkpoint_cb.best_model_path
                    else None
                )
                best_checkpoint_path = checkpoint_cb.best_model_path or None
        finally:
            os.chdir(original_cwd)

        # Free training-only objects before memory-heavy evaluation.
        del lit_model, best_ckpt
        torch.cuda.empty_cache()
        gc.collect()

        repr_path: Path | None = None
        presage_val_metrics: dict[str, float | None] = {}
        presage_test_metrics: dict[str, float | None] = {}
        presage_val_metrics_file = logs_dir / "presage_val_metrics.json"
        presage_test_metrics_file = logs_dir / "presage_test_metrics.json"
        try:
            deg_cache_dir = self.degs_cache_dir or (logs_dir / "presage_degs")
            degs = compute_or_load_presage_degs(
                adata=adata,
                perturbation_key=self.perturbation_key,
                control_label=self.control_label,
                cache_dir=deg_cache_dir,
                top_n_genes=2000,
            )
            single_cells = adata.copy()
            if single_cells.X.max() > 1000:
                sc.pp.normalize_total(single_cells, inplace=True)
                sc.pp.log1p(single_cells)
            single_cells.obs["gene"] = single_cells.obs[self.perturbation_key].astype(
                str
            )
            ctrl_cells = single_cells[
                single_cells.obs["gene"] == self.control_label
            ].copy()
            ctrl_mean = np.asarray(ctrl_cells.X.mean(axis=0), dtype=np.float32).ravel()
            # Keep single_cells.X sparse — ctrl_mean subtracted after pseudobulking in evaluator
            train_splits = np.array(
                [
                    self._normalize_perturbation(p)
                    for p in fold_splits["train"]
                    if self._normalize_perturbation(p) != self.control_label
                ]
            )
            eval_aux_files = self._resolve_eval_aux_files(
                dataset_name=dataset_name, seed=seed
            )
            evaluator = PresageEvaluatorWrapper(
                var_names=local_dm.train_dataset.var_names.astype(str).tolist(),
                degs=degs,
                ctrl_cells=ctrl_cells,
                train_splits=train_splits,
                single_cells=single_cells,
                ctrl_mean=ctrl_mean,
                dataset=dataset_name,
                seed=seed,
                geneset_file=eval_aux_files["geneset_file"],
                perturbation_cluster_file=eval_aux_files["perturbation_cluster_file"],
                ncells_per_perturbation_file=eval_aux_files[
                    "ncells_per_perturbation_file"
                ],
            )

            val_preds = self._predict_matrix(local_dm.val_dataset, device=device)
            val_tgts = np.asarray(local_dm.val_dataset.X, dtype=np.float32)
            val_keys = np.asarray(local_dm.val_dataset.perturb_keys, dtype=object)
            val_raw, val_summary = evaluator.evaluate_split(
                pert_keys=val_keys,
                tgts=val_tgts,
                preds=val_preds,
                test=False,
            )

            test_preds = self._predict_matrix(local_dm.test_dataset, device=device)
            test_tgts = np.asarray(local_dm.test_dataset.X, dtype=np.float32)
            test_keys = np.asarray(local_dm.test_dataset.perturb_keys, dtype=object)
            # Training ground truth for phenocopy evaluation.
            _train_eval_keys = np.asarray(
                local_dm.train_dataset.perturb_keys, dtype=object
            )
            _train_eval_tgts = np.asarray(local_dm.train_dataset.X, dtype=np.float32)
            if _train_eval_keys.size == 0:
                _train_eval_keys = None
                _train_eval_tgts = None
            test_raw, test_summary = evaluator.evaluate_split(
                pert_keys=test_keys,
                tgts=test_tgts,
                preds=test_preds,
                test=True,
                train_pert_keys=_train_eval_keys,
                train_tgts=_train_eval_tgts,
            )

            presage_val_metrics = val_summary
            presage_test_metrics = test_summary
            presage_val_metrics_file.write_text(
                json.dumps({"summary": val_summary, "raw": val_raw}, indent=2),
                encoding="utf-8",
            )
            presage_test_metrics_file.write_text(
                json.dumps({"summary": test_summary, "raw": test_raw}, indent=2),
                encoding="utf-8",
            )

            val_log = {}
            val_log.update(
                self._build_metric_log_payload(prefix="val", metrics=val_summary)
            )
            if self.log_raw_eval_metrics:
                val_log.update(
                    self._build_metric_log_payload(prefix="val_raw", metrics=val_raw)
                )
            test_log = {}
            test_log.update(
                self._build_metric_log_payload(prefix="test", metrics=test_summary)
            )
            if self.log_raw_eval_metrics:
                test_log.update(
                    self._build_metric_log_payload(prefix="test_raw", metrics=test_raw)
                )
            if val_log:
                self._log_metrics(logger, val_log, step=global_step)
            if test_log:
                self._log_metrics(logger, test_log, step=global_step)
        except (FileNotFoundError, KeyError, ValueError, RuntimeError, OSError) as exc:
            log.warning("PRESAGE val/test evaluator failed: %s", exc)

        if save_representations:
            repr_path = representation_dir / "latent_representations.h5ad"
            adata_repr = self._export_representations(device=device)
            adata_repr.write_h5ad(repr_path)

        summary = {
            "final_epoch": n_epochs,
            "total_steps": global_step,
            "best_val_loss": best_val_loss,
            "best_checkpoint": best_checkpoint_path,
            "fold_id": fold_id,
            "batch_size": self.batch_size,
            "presage_val_metrics_file": str(presage_val_metrics_file),
            "presage_test_metrics_file": str(presage_test_metrics_file),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return {
            "final_epoch": n_epochs,
            "representation_path": str(repr_path) if repr_path is not None else None,
            "fold_id": fold_id,
            "presage_val_metrics": presage_val_metrics,
            "presage_test_metrics": presage_test_metrics,
            "presage_val_metrics_file": str(presage_val_metrics_file),
            "presage_test_metrics_file": str(presage_test_metrics_file),
        }

    @staticmethod
    def _move_module_to_device(module: torch.nn.Module, device: torch.device) -> None:
        """Move a module's parameters, buffers, AND plain tensor attributes to *device*.

        ``nn.Module.to()`` only moves registered parameters and buffers.  The
        upstream PRESAGE model stores ``gene_embeddings``, ``mask``, and
        ``GATPool.edge_index`` as plain tensor attributes that are invisible to
        ``.to()``.  This helper walks every sub-module and moves those tensors
        as well.
        """
        module.to(device)
        for mod in module.modules():
            for attr, val in vars(mod).items():
                if isinstance(val, torch.Tensor) and not isinstance(
                    val, torch.nn.Parameter
                ):
                    setattr(mod, attr, val.to(device))
                elif isinstance(val, dict):
                    for k, v in val.items():
                        if isinstance(v, torch.Tensor):
                            val[k] = v.to(device)

    def _predict_matrix(self, dataset: Any, device: torch.device) -> np.ndarray:
        if self._presage_model is None:
            raise ValueError("Model not trained.")
        self._move_module_to_device(self._presage_model, device)
        loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False, drop_last=False
        )
        preds: list[np.ndarray] = []
        self._presage_model.eval()
        with torch.no_grad():
            for batch in loader:
                out, _, _ = self._presage_model(
                    batch["inds"].to(device),
                    batch["cov"].to(device),
                )
                preds.append(out.detach().cpu().numpy())
        if not preds:
            return np.zeros((0, dataset.X.shape[1]), dtype=np.float32)
        return np.concatenate(preds, axis=0).astype(np.float32)

    def _predict_repr(
        self, dataset: Any, split_name: str, device: torch.device
    ) -> ad.AnnData:
        if self._presage_model is None:
            raise ValueError("Model not trained.")
        X = self._predict_matrix(dataset=dataset, device=device)
        obs = {
            self.perturbation_key: dataset.perturb_keys.tolist(),
            "split": [split_name] * dataset.X.shape[0],
        }
        return ad.AnnData(X=X.astype(np.float32), obs=obs)

    def _export_representations(self, device: torch.device) -> ad.AnnData:
        if self._local_dm is None:
            raise ValueError("Data module not initialized.")
        adatas = [
            self._predict_repr(self._local_dm.train_dataset, "train", device),
            self._predict_repr(self._local_dm.val_dataset, "val", device),
            self._predict_repr(self._local_dm.test_dataset, "test", device),
        ]
        return ad.concat(adatas, axis=0, join="outer")

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Return the PRESAGE prediction as both output and embedding."""
        emb = self.get_representation(x, **kwargs)
        return {"output": emb, "embedding": emb}

    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Return the PRESAGE latent prediction for ``x``."""
        del kwargs
        if self._presage_model is None:
            raise ValueError("Model not trained. Call fit() first.")
        with torch.no_grad():
            pred, _, _ = self._presage_model(
                x, torch.zeros((x.shape[0], 0), device=x.device)
            )
        return pred

    def compute_loss(
        self, batch: dict[str, torch.Tensor], training: bool = True
    ) -> dict[str, torch.Tensor]:
        """Return the precomputed loss carried in ``batch`` (else zero)."""
        del training
        return {"loss": batch["loss"] if "loss" in batch else torch.tensor(0.0)}

    def save_checkpoint(self, dir_path: str | Path, overwrite: bool = True) -> None:
        """Save the trained PRESAGE model state dict to ``dir_path``."""
        if self._presage_model is None:
            raise ValueError("No model to save. Call fit() first.")
        dir_path = Path(dir_path)
        if dir_path.exists() and not overwrite:
            raise FileExistsError(f"Checkpoint path exists: {dir_path}")
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._presage_model.state_dict(), dir_path)

    def load_checkpoint(self, dir_path: str | Path, adata: ad.AnnData) -> None:
        """Load PRESAGE model weights from ``dir_path``."""
        del adata
        dir_path = Path(dir_path)
        if not dir_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {dir_path}")
        if self._presage_model is None:
            raise ValueError("Initialize and train model before loading checkpoint.")
        state = torch.load(dir_path, map_location="cpu")
        self._presage_model.load_state_dict(state)
