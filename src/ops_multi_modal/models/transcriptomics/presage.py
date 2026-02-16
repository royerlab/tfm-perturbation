"""PRESAGE wrapper for transcriptomics modeling in ops_multi_modal."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Optional

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import torch
from torch.utils.data import DataLoader

from ops_multi_modal.models.base import BaseModel

log = logging.getLogger(__name__)


class _LocalPresageDataModule:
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
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.split_path = split_path
        self.batch_size = batch_size
        self.perturb_field = perturb_field
        self.control_key = control_key
        self.seed = str(seed)
        self.X_train_pca = None


class PRESAGEModel(BaseModel):
    """External PRESAGE integration using fixed external split JSON."""

    def __init__(
        self,
        modality: str = "transcriptomics",
        presage_repo_path: str = "/hpc/mydata/giovanni.palla/repos/PRESAGE",
        split_json_path: str = "/hpc/projects/icd.fast.ops/multpert/cellxstate/fold_splits.json",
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
    ) -> None:
        super().__init__(modality=modality)
        self.presage_repo_path = Path(presage_repo_path)
        self.split_json_path = Path(split_json_path)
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

        self._presage_model: Any | None = None
        self._presage_scdataset_cls: Any | None = None
        self._local_dm: _LocalPresageDataModule | None = None

    @staticmethod
    def _load_module(module_path: Path, module_name: str) -> Any:
        spec = importlib.util.spec_from_file_location(module_name, str(module_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module from {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _check_dependencies(self) -> None:
        if not self.presage_repo_path.exists():
            raise FileNotFoundError(f"PRESAGE repo not found: {self.presage_repo_path}")
        if not self.split_json_path.exists():
            raise FileNotFoundError(f"Split json not found: {self.split_json_path}")

    def _resolve_pathway_file(self) -> str:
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

    @staticmethod
    def _sanitize_perturbation(x: str) -> str:
        return x.replace("+", "_").replace("ctrl", "").strip("_") or "control"

    def _load_fold_splits(self, split_id: int) -> dict[str, list[str]]:
        payload = json.loads(self.split_json_path.read_text(encoding="utf-8"))
        if {"train", "val", "test"}.issubset(payload.keys()):
            base = payload
        else:
            key = str(split_id)
            if key not in payload:
                raise KeyError(
                    f"Fold '{split_id}' not found in split json: {self.split_json_path}"
                )
            base = payload[key]
        required = {"train", "val", "test"}
        if not required.issubset(base.keys()):
            raise ValueError(
                "Split JSON must contain train/val/test keys in selected fold."
            )
        return {
            "train": [str(v) for v in base["train"]],
            "val": [str(v) for v in base["val"]],
            "test": [str(v) for v in base["test"]],
        }

    def _prepare_adata_from_datamodule(self, datamodule: Any) -> ad.AnnData:
        if getattr(datamodule, "adata_rna", None) is not None:
            adata = datamodule.adata_rna.copy()
        elif getattr(datamodule, "rna_zarr_path", None):
            adata = ad.read_zarr(datamodule.rna_zarr_path)
        else:
            raise ValueError(
                "Datamodule must expose `adata_rna` or `rna_zarr_path` for PRESAGE."
            )
        perturbation_col = getattr(datamodule, "perturbation_col", self.perturbation_key)
        if perturbation_col not in adata.obs:
            raise KeyError(f"Missing perturbation column '{perturbation_col}' in AnnData.")
        if hasattr(adata.X, "toarray"):
            adata.X = adata.X.toarray()
        adata.obs[self.perturbation_key] = (
            adata.obs[perturbation_col].astype(str).map(self._sanitize_perturbation)
        )
        return adata

    def _subset_for_split(
        self, adata: ad.AnnData, split_perts: list[str], control_label: str
    ) -> ad.AnnData:
        split_set = {self._sanitize_perturbation(p) for p in split_perts}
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
    ) -> _LocalPresageDataModule:
        datamodule_mod = self._load_module(
            self.presage_repo_path / "src" / "datamodule.py",
            "presage_datamodule_src",
        )
        sc_dataset_cls = getattr(datamodule_mod, "scPerturbData")
        self._presage_scdataset_cls = sc_dataset_cls

        train_adata = self._subset_for_split(adata, fold_splits["train"], self.control_label)
        val_adata = self._subset_for_split(adata, fold_splits["val"], self.control_label)
        test_adata = self._subset_for_split(adata, fold_splits["test"], self.control_label)

        train_dataset = sc_dataset_cls(
            train_adata,
            perturb_field=self.perturbation_key,
            control_key=self.control_label,
            use_pseudobulk=self.use_pseudobulk,
            z_score=self.z_score,
        )
        val_dataset = sc_dataset_cls(
            val_adata,
            perturb_field=self.perturbation_key,
            control_key=self.control_label,
            use_pseudobulk=self.use_pseudobulk,
            z_score=self.z_score,
        )
        test_dataset = sc_dataset_cls(
            test_adata,
            perturb_field=self.perturbation_key,
            control_key=self.control_label,
            use_pseudobulk=self.use_pseudobulk,
            z_score=self.z_score,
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
            "source": "ops_multi_modal",
            "dataset": dataset_name,
            "node2vec_walk_length": self.node2vec_walk_length,
            "node2vec_context_size": self.node2vec_context_size,
            "node2vec_walks_per_node": self.node2vec_walks_per_node,
            "node2vec_num_negative_samples": self.node2vec_num_negative_samples,
            "node2vec_p": self.node2vec_p,
            "node2vec_q": self.node2vec_q,
            "node2vec_batchsize": self.node2vec_batchsize,
        }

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
        del data_path, context_key, train_ratio, val_ratio, test_ratio, n_cells, counts_layer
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
        metrics_path = logs_dir / "presage_train_metrics.jsonl"
        summary_path = logs_dir / "presage_train_summary.json"

        if datamodule is None:
            raise ValueError("PRESAGEModel currently requires an external datamodule.")

        fold_id = int(getattr(datamodule, "split_id", self.split_id))
        adata = self._prepare_adata_from_datamodule(datamodule)
        fold_splits = self._load_fold_splits(fold_id)
        local_dm = self._build_local_dm(adata=adata, fold_splits=fold_splits, split_id=fold_id)
        self._local_dm = local_dm

        presage_mod = self._load_module(
            self.presage_repo_path / "src" / "presage.py",
            "presage_model_src",
        )
        presage_cls = getattr(presage_mod, "PRESAGE")

        original_cwd = Path.cwd()
        os.chdir(self.presage_repo_path)
        try:
            self._presage_model = presage_cls(
                self._presage_config(dataset_name="cellxstate"),
                local_dm,
                input_dimension=0,
                output_dimension=local_dm.train_dataset.X.shape[1],
            )

            model = self._presage_model
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            model.train()
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )

            train_loader = DataLoader(
                local_dm.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=True,
            )
            n_epochs = int(max_epochs or self.max_epochs)
            global_step = 0
            for epoch_idx in range(n_epochs):
                epoch_losses: list[float] = []
                for batch in train_loader:
                    src = batch["inds"].to(device)
                    cov = batch["cov"].to(device)
                    tgt = batch["expr"].to(device)
                    optimizer.zero_grad()
                    pred, tensor, _ = model(src, cov)
                    loss = model.compute_loss(pred, tgt, tensor)
                    loss.backward()
                    optimizer.step()
                    loss_value = float(loss.detach().cpu().item())
                    epoch_losses.append(loss_value)
                    global_step += 1
                    if global_step % self.log_every_n_steps == 0:
                        step_metrics = {"train/loss_step": loss_value}
                        with metrics_path.open("a", encoding="utf-8") as f:
                            f.write(
                                json.dumps(
                                    {"step": global_step, "epoch": epoch_idx, **step_metrics}
                                )
                                + "\n"
                            )
                        self._log_metrics(logger, step_metrics, step=global_step)

                mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
                epoch_metrics = {
                    "train/loss_epoch": mean_loss,
                    "train/epoch": float(epoch_idx),
                    "train/steps_seen": float(global_step),
                }
                self._log_metrics(logger, epoch_metrics, step=global_step)
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps({"epoch": epoch_idx, "step": global_step, **epoch_metrics})
                        + "\n"
                    )
        finally:
            os.chdir(original_cwd)

        repr_path: Optional[Path] = None
        if save_representations:
            repr_path = representation_dir / "latent_representations.h5ad"
            adata_repr = self._export_representations(device=device)
            adata_repr.write_h5ad(repr_path)

        summary = {
            "final_epoch": n_epochs,
            "total_steps": global_step,
            "fold_id": fold_id,
            "batch_size": self.batch_size,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return {
            "final_epoch": n_epochs,
            "representation_path": str(repr_path) if repr_path is not None else None,
            "fold_id": fold_id,
        }

    def _predict_repr(self, dataset: Any, split_name: str, device: torch.device) -> ad.AnnData:
        if self._presage_model is None:
            raise ValueError("Model not trained.")
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, drop_last=False)
        preds: list[np.ndarray] = []
        self._presage_model.eval()
        with torch.no_grad():
            for batch in loader:
                out, _, _ = self._presage_model(
                    batch["inds"].to(device),
                    batch["cov"].to(device),
                )
                preds.append(out.detach().cpu().numpy())
        X = np.concatenate(preds, axis=0) if preds else np.zeros((0, 1), dtype=np.float32)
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
        emb = self.get_representation(x, **kwargs)
        return {"output": emb, "embedding": emb}

    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        del kwargs
        if self._presage_model is None:
            raise ValueError("Model not trained. Call fit() first.")
        with torch.no_grad():
            pred, _, _ = self._presage_model(x, torch.zeros((x.shape[0], 0), device=x.device))
        return pred

    def compute_loss(
        self, batch: dict[str, torch.Tensor], training: bool = True
    ) -> dict[str, torch.Tensor]:
        del training
        return {"loss": batch["loss"] if "loss" in batch else torch.tensor(0.0)}

    def save_checkpoint(self, dir_path: str | Path, overwrite: bool = True) -> None:
        if self._presage_model is None:
            raise ValueError("No model to save. Call fit() first.")
        dir_path = Path(dir_path)
        if dir_path.exists() and not overwrite:
            raise FileExistsError(f"Checkpoint path exists: {dir_path}")
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._presage_model.state_dict(), dir_path)

    def load_checkpoint(self, dir_path: str | Path, adata: ad.AnnData) -> None:
        del adata
        dir_path = Path(dir_path)
        if not dir_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {dir_path}")
        if self._presage_model is None:
            raise ValueError("Initialize and train model before loading checkpoint.")
        state = torch.load(dir_path, map_location="cpu")
        self._presage_model.load_state_dict(state)
