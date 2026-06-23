"""scLAMBDA wrapper for perturbation prediction in tfm_perturbation.

Trains a disentangled VAE (scLAMBDA) on single-cell expression data
using GenePT gene embeddings. Default config: 200 epochs, batch_size=500,
lr=5e-4, StepLR(30, 0.2), latent_dim=30, lambda_MI=200.

Reference: Wang et al., scLAMBDA (https://github.com/gefeiwang/scLAMBDA)
"""

from __future__ import annotations

import gc
import json
import logging
import sys
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch

from tfm_perturbation.evaluation import compute_or_load_presage_degs
from tfm_perturbation.models.base import BaseModel
from tfm_perturbation.models.transcriptomics.tabicl_multiview import (
    _build_presage_evaluator,
    _build_rna_logfc_adata,
    _normalize_labels,
    _to_json_safe,
    _validate_split_disjointness,
)
from tfm_perturbation.utils import (
    load_split_json,
    normalize_perturbation_label,
    to_dense_float32,
)

log = logging.getLogger(__name__)

_SCLAMBDA_REPO = "/hpc/projects/icd.fast.ops/multpert/sclambda/repo"


def _ensure_sclambda_importable() -> None:
    """Add the scLAMBDA repo to sys.path if not already importable."""
    try:
        import sclambda  # noqa: F401
    except ImportError:
        if _SCLAMBDA_REPO not in sys.path:
            sys.path.insert(0, _SCLAMBDA_REPO)


def _load_genept_embeddings(
    pkl_path: str | Path,
) -> dict[str, np.ndarray]:
    """Load GenePT embeddings from a pickled DataFrame.

    Returns
    -------
    dict
        Mapping ``{gene_name: np.ndarray(emb_dim,)}``.
    """
    df = pd.read_pickle(pkl_path)
    return {
        str(gene): np.asarray(df.loc[gene].values, dtype=np.float32)
        for gene in df.index
    }


class ScLAMBDAModel(BaseModel):
    """scLAMBDA disentangled VAE for perturbation prediction.

    Parameters
    ----------
    sclambda_repo_path
        Path to the cloned scLAMBDA repository.
    genept_embedding_path
        Path to pickled GenePT embeddings DataFrame.
    split_json_path
        Path to fold-split JSON.
    split_id
        Which fold to use.
    control_label
        Control-cell label.
    perturbation_key
        AnnData obs column with perturbation labels.
    training_epochs
        Number of training epochs.
    batch_size
        Training batch size.
    learning_rate
        Initial learning rate.
    latent_dim
        VAE latent space dimensionality.
    lambda_MI
        MINE mutual-information penalty weight.
    """

    def __init__(
        self,
        modality: str = "transcriptomics",
        sclambda_repo_path: str = _SCLAMBDA_REPO,
        genept_embedding_path: str = (
            "/hpc/projects/icd.fast.ops/multpert/presage/cache/"
            "other_embeddings/GenePT_ada.pkl"
        ),
        split_json_path: str | None = None,
        split_id: int = 0,
        control_label: str = "control",
        perturbation_key: str = "perturbation",
        batch_key: str | None = "Batch",
        training_epochs: int = 200,
        batch_size: int = 500,
        learning_rate: float = 5e-4,
        latent_dim: int = 30,
        hidden_dim: int = 512,
        lambda_MI: int = 200,
        # train.py compat
        max_epochs: int = 200,
        accelerator: str = "auto",
        devices: str = "auto",
        log_every_n_steps: int = 20,
        presage_data_root: str | None = (
            "/hpc/projects/icd.fast.ops/multpert/presage/data"
        ),
        degs_cache_dir: str | None = None,
        log_raw_eval_metrics: bool = True,
        strict_split_checks: bool = True,
        pct_train: float = 1.0,
        pct_train_seed: int = 42,
        ctrl_size: int | None = 5000,
    ) -> None:
        super().__init__(modality=modality)
        self.sclambda_repo_path = sclambda_repo_path
        self.genept_embedding_path = Path(genept_embedding_path)
        self.split_json_path = (
            Path(str(split_json_path)) if split_json_path not in (None, "") else None
        )
        self.split_id = int(split_id)
        self.control_label = control_label
        self.perturbation_key = perturbation_key
        self.batch_key = str(batch_key) if batch_key not in (None, "", "None") else None
        self.training_epochs = int(training_epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.lambda_MI = int(lambda_MI)
        self.max_epochs = int(max_epochs)
        self.accelerator = accelerator
        self.devices = devices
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
        self.ctrl_size = int(ctrl_size) if ctrl_size is not None else None

    # -- helpers -------------------------------------------------------

    def _prepare_adata_from_datamodule(self, datamodule: Any) -> ad.AnnData:
        """Load AnnData and normalise perturbation labels."""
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
            raise ValueError("Datamodule must expose `adata_rna` or `data_file_path`.")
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
                f"Control label '{self.control_label}' missing in AnnData."
            )
        return adata

    def _prepare_sclambda_adata(
        self,
        adata: ad.AnnData,
        fold_splits: dict[str, list[str]],
    ) -> ad.AnnData:
        """Prepare AnnData for scLAMBDA: dense, log-norm, condition + split columns."""
        # Ensure dense
        adata.X = to_dense_float32(adata.X)

        # Log-normalize if raw counts
        if adata.X.max() > 1000:
            sc.pp.normalize_total(adata, inplace=True)
            sc.pp.log1p(adata)

        # Set 'condition' column (scLAMBDA convention: 'ctrl' for controls)
        adata.obs["condition"] = adata.obs[self.perturbation_key].astype(str).copy()
        adata.obs.loc[adata.obs["condition"] == self.control_label, "condition"] = (
            "ctrl"
        )

        # Set 'split' column based on fold_splits
        adata.obs["split"] = "unused"
        for split_name, perts in fold_splits.items():
            mask = adata.obs[self.perturbation_key].isin(set(perts))
            adata.obs.loc[mask, "split"] = split_name
        # Controls go into train
        ctrl_mask = adata.obs[self.perturbation_key] == self.control_label
        adata.obs.loc[ctrl_mask, "split"] = "train"
        # Drop cells not in any split
        adata = adata[adata.obs["split"] != "unused"].copy()

        return adata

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
        """Train scLAMBDA, predict, evaluate, return metrics."""
        del data_path, perturbation_key, context_key, train_ratio, val_ratio
        del test_ratio, n_cells, counts_layer, max_epochs, accelerator, devices
        del save_representations

        if datamodule is None:
            raise ValueError("ScLAMBDAModel requires an external datamodule.")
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
        fold_splits = load_split_json(split_json_path=split_json_path, split_id=fold_id)
        fold_splits = {
            k: _normalize_labels(v, self.control_label) for k, v in fold_splits.items()
        }
        if self.pct_train < 1.0:
            rng = np.random.RandomState(self.pct_train_seed)
            train_all = fold_splits["train"]
            n_keep = max(1, int(len(train_all) * self.pct_train))
            fold_splits["train"] = sorted(
                rng.choice(train_all, size=n_keep, replace=False)
            )
            log.info(
                "[scLAMBDA] pct_train=%.2f: subsampled %d -> %d train perts",
                self.pct_train,
                len(train_all),
                len(fold_splits["train"]),
            )
        _validate_split_disjointness(
            fold_splits=fold_splits, strict=self.strict_split_checks
        )
        log.info("[scLAMBDA] fold=%d", fold_id)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "sclambda_ckpt"

        # -- load and prepare AnnData --
        adata = self._prepare_adata_from_datamodule(datamodule=datamodule)
        dataset_name = str(getattr(datamodule, "dataset", "presage"))
        log.info(
            "[scLAMBDA] AnnData: n_obs=%d n_vars=%d",
            adata.n_obs,
            adata.n_vars,
        )

        # Keep a copy of adata BEFORE scLAMBDA modifies it (for evaluation)
        adata_eval = adata.copy()

        sclambda_adata = self._prepare_sclambda_adata(adata, fold_splits)

        # -- load GenePT embeddings --
        log.info(
            "[scLAMBDA] Loading GenePT embeddings from %s", self.genept_embedding_path
        )
        gene_emb_full = _load_genept_embeddings(self.genept_embedding_path)

        # Check coverage: which perturbed genes have embeddings?
        all_perts = set(sclambda_adata.obs["condition"].unique()) - {"ctrl"}
        missing = [p for p in all_perts if p not in gene_emb_full]
        if missing:
            log.warning(
                "[scLAMBDA] %d/%d perturbed genes missing GenePT embeddings, "
                "dropping from data: %s",
                len(missing),
                len(all_perts),
                missing[:10],
            )
            sclambda_adata = sclambda_adata[
                ~sclambda_adata.obs["condition"].isin(set(missing))
            ].copy()
            # Also remove from fold splits
            for k in fold_splits:
                fold_splits[k] = [
                    p
                    for p in fold_splits[k]
                    if p not in missing and p != self.control_label
                ]

        gene_emb = {
            g: gene_emb_full[g] for g in all_perts - set(missing) if g in gene_emb_full
        }

        log.info(
            "[scLAMBDA] Gene embedding coverage: %d / %d perturbations",
            len(gene_emb),
            len(all_perts),
        )
        log.info(
            "[scLAMBDA] Training data: %d cells",
            int((sclambda_adata.obs["split"] == "train").sum()),
        )

        # -- train scLAMBDA --
        _ensure_sclambda_importable()
        from sclambda.model import (
            Model as ScLambdaModel,  # type: ignore[import-untyped]
        )

        ckpt_path = model_path / "ckpt.pth"
        sclambda_model = ScLambdaModel(
            adata=sclambda_adata,
            gene_emb=gene_emb,
            split_name="split",
            latent_dim=self.latent_dim,
            hidden_dim=self.hidden_dim,
            training_epochs=self.training_epochs,
            batch_size=self.batch_size,
            lambda_MI=self.lambda_MI,
            seed=seed,
            model_path=str(model_path),
            multi_gene=False,
            ctrl_size=self.ctrl_size,
        )

        if ckpt_path.exists():
            log.info("Found existing scLAMBDA checkpoint, loading: %s", ckpt_path)
            sclambda_model.load_pretrain()
        else:
            log.info(
                "[scLAMBDA] Starting training for %d epochs...", self.training_epochs
            )
            sclambda_model.train()
            log.info("[scLAMBDA] Training complete.")

        # -- predict val/test --
        ctrl_mean = sclambda_model.ctrl_mean  # (n_genes,)

        val_perts = [
            p for p in fold_splits["val"] if p != self.control_label and p in gene_emb
        ]
        test_perts = [
            p for p in fold_splits["test"] if p != self.control_label and p in gene_emb
        ]

        log.info(
            "[scLAMBDA] Predicting %d val + %d test perturbations",
            len(val_perts),
            len(test_perts),
        )

        with torch.no_grad():
            val_pred_dict = sclambda_model.predict(val_perts, return_type="mean")
            test_pred_dict = sclambda_model.predict(test_perts, return_type="mean")

        # Convert absolute predictions to delta
        val_preds = (
            np.vstack([val_pred_dict[p] - ctrl_mean for p in val_perts]).astype(
                np.float32
            )
            if val_perts
            else np.zeros((0, adata.n_vars), dtype=np.float32)
        )

        test_preds = (
            np.vstack([test_pred_dict[p] - ctrl_mean for p in test_perts]).astype(
                np.float32
            )
            if test_perts
            else np.zeros((0, adata.n_vars), dtype=np.float32)
        )

        # Free scLAMBDA model
        del sclambda_model
        torch.cuda.empty_cache()
        gc.collect()

        # -- build ground-truth logFC for evaluation --
        adata_logfc = _build_rna_logfc_adata(
            adata=adata_eval,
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

        # Build ground-truth target arrays
        val_tgts = (
            np.vstack(
                [gene_matrix[gene_index[p]] for p in val_perts if p in gene_index]
            ).astype(np.float32)
            if val_perts
            else np.zeros((0, len(gene_names)), dtype=np.float32)
        )
        val_keys = np.array([p for p in val_perts if p in gene_index], dtype=object)
        # Filter predictions to match available ground truth
        val_mask = [p in gene_index for p in val_perts]
        val_preds = val_preds[val_mask]

        test_tgts = (
            np.vstack(
                [gene_matrix[gene_index[p]] for p in test_perts if p in gene_index]
            ).astype(np.float32)
            if test_perts
            else np.zeros((0, len(gene_names)), dtype=np.float32)
        )
        test_keys = np.array([p for p in test_perts if p in gene_index], dtype=object)
        test_mask = [p in gene_index for p in test_perts]
        test_preds = test_preds[test_mask]

        # -- PRESAGE evaluator --
        deg_cache_dir = self.degs_cache_dir or (logs_dir / "sclambda_degs")
        degs = compute_or_load_presage_degs(
            adata=adata_eval,
            perturbation_key=self.perturbation_key,
            control_label=self.control_label,
            cache_dir=deg_cache_dir,
            top_n_genes=2000,
        )
        evaluator, _train_eval_keys, _train_eval_tgts = _build_presage_evaluator(
            adata=adata_eval,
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

        val_raw, val_summary = evaluator.evaluate_split(
            pert_keys=val_keys,
            tgts=val_tgts,
            preds=val_preds,
            test=False,
        )
        test_raw, test_summary = evaluator.evaluate_split(
            pert_keys=test_keys,
            tgts=test_tgts,
            preds=test_preds,
            test=True,
            train_pert_keys=_train_eval_keys,
            train_tgts=_train_eval_tgts,
        )
        log.info("[scLAMBDA] val summary: %s", val_summary)
        log.info("[scLAMBDA] test summary: %s", test_summary)

        # -- log to wandb --
        val_log: dict[str, float] = {}
        test_log: dict[str, float] = {}
        val_log.update(
            self._build_metric_log_payload(prefix="val", metrics=val_summary)
        )
        if self.log_raw_eval_metrics:
            val_log.update(
                self._build_metric_log_payload(prefix="val_raw", metrics=val_raw)
            )
        test_log.update(
            self._build_metric_log_payload(prefix="test", metrics=test_summary)
        )
        if self.log_raw_eval_metrics:
            test_log.update(
                self._build_metric_log_payload(prefix="test_raw", metrics=test_raw)
            )
        if val_log:
            self._log_metrics(logger, val_log, step=0)
        if test_log:
            self._log_metrics(logger, test_log, step=0)

        # -- write JSON files --
        val_metrics_path = logs_dir / "sclambda_val_metrics.json"
        test_metrics_path = logs_dir / "sclambda_test_metrics.json"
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

        return {
            "fold_id": fold_id,
            "presage_val_metrics": val_summary,
            "presage_test_metrics": test_summary,
            "presage_val_metrics_file": str(val_metrics_path),
            "presage_test_metrics_file": str(test_metrics_path),
        }

    # -- BaseModel stubs -----------------------------------------------

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Return the input unchanged as both output and embedding."""
        del kwargs
        return {"output": x, "embedding": x}

    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Return the input embedding unchanged (inference-only model)."""
        del kwargs
        return x

    def compute_loss(
        self, batch: dict[str, torch.Tensor], training: bool = True
    ) -> dict[str, torch.Tensor]:
        """Return the precomputed loss carried in ``batch`` (else zero)."""
        del training
        return {"loss": batch.get("loss", torch.tensor(0.0))}

    def save_checkpoint(self, dir_path: str | Path, overwrite: bool = True) -> None:
        """Persist the scLAMBDA checkpoint to ``dir_path``."""
        dir_path = Path(dir_path)
        if dir_path.exists() and not overwrite:
            raise FileExistsError(f"Checkpoint path exists: {dir_path}")
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        dir_path.write_text(
            json.dumps({"model": "ScLAMBDAModel"}, indent=2),
            encoding="utf-8",
        )
