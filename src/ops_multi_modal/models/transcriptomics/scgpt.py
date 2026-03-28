"""scGPT wrapper for perturbation prediction in ops_multi_modal.

Fine-tunes the whole-human scGPT transformer on pseudobulk
control→perturbed expression prediction with MSE loss, following
the recipe described in the PRESAGE paper (Cui et al., Nature Methods 2024).
"""

from __future__ import annotations

import gc
import json
import logging
import sys
import types
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

from ops_multi_modal.evaluation import compute_or_load_presage_degs
from ops_multi_modal.models.base import BaseModel
from ops_multi_modal.models.transcriptomics.presage import _LocalScPerturbData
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
# Lightweight vocabulary (avoids torchtext dependency)
# ------------------------------------------------------------------


class _SimpleGeneVocab:
    """Minimal gene vocabulary backed by a JSON token→index mapping.

    Provides ``__getitem__``, ``__contains__``, and ``__len__``
    matching the subset of the ``GeneVocab`` API that
    :class:`TransformerModel` needs (pad-token lookup).
    """

    def __init__(self, token2idx: dict[str, int]) -> None:
        self._stoi: dict[str, int] = dict(token2idx)
        self._itos: dict[int, str] = {v: k for k, v in self._stoi.items()}
        self._default_index: int | None = self._stoi.get("<pad>")

    @classmethod
    def from_file(cls, path: str | Path) -> _SimpleGeneVocab:
        """Load vocabulary from a JSON file."""
        with open(path) as f:
            return cls(json.load(f))

    def __getitem__(self, token: str) -> int:
        if token in self._stoi:
            return self._stoi[token]
        if self._default_index is not None:
            return self._default_index
        raise KeyError(token)

    def __contains__(self, token: object) -> bool:
        return token in self._stoi

    def __len__(self) -> int:
        return len(self._stoi)

    def __call__(self, tokens: list[str]) -> list[int]:
        """Batch lookup, matches GeneVocab.__call__."""
        return [self[t] for t in tokens]

    def set_default_index(self, idx: int) -> None:
        self._default_index = idx

    def get_stoi(self) -> dict[str, int]:
        return dict(self._stoi)

    def append_token(self, token: str) -> None:
        if token not in self._stoi:
            idx = max(self._stoi.values()) + 1 if self._stoi else 0
            self._stoi[token] = idx
            self._itos[idx] = token


def _import_scgpt_model() -> type:
    """Import ``scgpt.model.model.TransformerModel``.

    scGPT's top-level ``__init__`` eagerly imports the tokenizer
    subpackage which depends on ``torchtext``.  ``torchtext`` is
    broken with recent PyTorch builds, so we shim it before the
    first ``import scgpt`` touches the module loader.
    """
    if "torchtext" not in sys.modules:
        _tv = types.ModuleType("torchtext")
        _tv_vocab = types.ModuleType("torchtext.vocab")

        class _FakeVocab:
            pass

        _tv_vocab.Vocab = _FakeVocab  # type: ignore[attr-defined]
        _tv.vocab = _tv_vocab  # type: ignore[attr-defined]
        sys.modules["torchtext"] = _tv
        sys.modules["torchtext.vocab"] = _tv_vocab

    from scgpt.model.model import TransformerModel  # type: ignore[import-untyped]

    return TransformerModel


def _load_pretrained_weights(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
) -> None:
    """Load pretrained weights, remapping flash-attn keys if needed."""
    use_flash = getattr(model, "use_fast_transformer", False)
    if not use_flash:
        state_dict = {
            k.replace("Wqkv.", "in_proj_"): v for k, v in state_dict.items()
        }
    model_dict = model.state_dict()
    matched = {
        k: v
        for k, v in state_dict.items()
        if k in model_dict and v.shape == model_dict[k].shape
    }
    model_dict.update(matched)
    model.load_state_dict(model_dict)
    log.info(
        "Loaded %d / %d pretrained parameters into scGPT",
        len(matched),
        len(state_dict),
    )


# ------------------------------------------------------------------
# Dataset
# ------------------------------------------------------------------


class _ScGPTDataset(Dataset):
    """Wraps pseudobulk data for scGPT fine-tuning.

    Selects up to ``max_seq_len - 1`` vocab genes (the best are chosen
    once at init time by absolute control-mean expression) so the full
    input including ``<cls>`` fits the transformer's positional budget.

    Each sample provides:
    - ``gene_ids``: scGPT token IDs (``<cls>`` + selected genes)
    - ``values``: control-mean expression (0 for ``<cls>``)
    - ``target``: delta expression for selected genes only
    """

    def __init__(
        self,
        sc_perturb_data: _LocalScPerturbData,
        vocab: _SimpleGeneVocab,
        cls_id: int,
        pad_id: int,
        max_seq_len: int = 1200,
    ) -> None:
        self.perturb_keys = sc_perturb_data.perturb_keys
        self.X = sc_perturb_data.X  # delta expression (n_perts, n_genes)
        self.indmtx = sc_perturb_data.indmtx  # perturbation indicator
        self.var_names = sc_perturb_data.var_names.astype(str).tolist()

        # Compute control mean expression from the underlying data
        ctrl_X = _LocalScPerturbData._to_dense_array(sc_perturb_data.controls.X)
        self.control_mean = np.mean(ctrl_X, axis=0).astype(np.float32)

        # Map dataset genes to scGPT vocab
        self.vocab_mask = np.array(
            [g in vocab for g in self.var_names], dtype=bool
        )
        self.gene_ids_all = np.array(
            [vocab[g] if g in vocab else pad_id for g in self.var_names],
            dtype=np.int64,
        )
        all_vocab_indices = np.flatnonzero(self.vocab_mask)
        n_all_vocab = int(all_vocab_indices.shape[0])

        # Cap at max_seq_len - 1 (reserve 1 for <cls> token).
        # Keep genes with highest absolute control expression.
        max_genes = max_seq_len - 1
        if n_all_vocab > max_genes:
            abs_expr = np.abs(self.control_mean[all_vocab_indices])
            top_k = np.argsort(abs_expr)[::-1][:max_genes]
            top_k.sort()  # preserve original gene order
            self.vocab_indices = all_vocab_indices[top_k]
            log.info(
                "scGPT: capped vocab genes from %d to %d (max_seq_len=%d)",
                n_all_vocab,
                max_genes,
                max_seq_len,
            )
        else:
            self.vocab_indices = all_vocab_indices

        self.n_vocab_genes = int(self.vocab_indices.shape[0])
        log.info(
            "scGPT vocab coverage: %d / %d genes (using %d)",
            n_all_vocab,
            len(self.var_names),
            self.n_vocab_genes,
        )

        self.cls_id = cls_id
        self.pad_id = pad_id

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        vi = self.vocab_indices
        # gene IDs for selected vocab genes, prepended with <cls>
        gene_ids = np.concatenate([[self.cls_id], self.gene_ids_all[vi]])
        # expression values: control mean for vocab genes, prepended with 0
        values = np.concatenate([[0.0], self.control_mean[vi]])
        # target: delta expression for selected vocab genes only
        target = self.X[i][vi]

        return {
            "gene_ids": torch.from_numpy(gene_ids.astype(np.int64)),
            "values": torch.from_numpy(values.astype(np.float32)),
            "target": torch.from_numpy(target.astype(np.float32)),
        }


# ------------------------------------------------------------------
# Lightning wrapper
# ------------------------------------------------------------------


class _ScGPTLitWrapper(pl.LightningModule):
    """Thin Lightning wrapper for scGPT fine-tuning with MSE loss."""

    def __init__(
        self,
        model: torch.nn.Module,
        learning_rate: float = 1e-4,
        lr_decay: float = 0.9,
    ) -> None:
        super().__init__()
        self.model = model
        self.lr = learning_rate
        self.lr_decay = lr_decay

    def _forward_mse(
        self, batch: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Encode → ExprDecoder on gene positions → MSE against target delta."""
        gene_ids = batch["gene_ids"]
        values = batch["values"]
        target = batch["target"]

        src_key_padding_mask = gene_ids.eq(
            self.model.encoder.embedding.padding_idx
        )
        transformer_output = self.model._encode(
            gene_ids,
            values,
            src_key_padding_mask=src_key_padding_mask,
        )
        # Gene-position hidden states (skip <cls> at position 0)
        gene_hidden = transformer_output[:, 1:, :]  # (batch, n_genes, d_model)
        # ExprDecoder returns {"pred": (batch, n_genes)}
        pred = self.model.decoder(gene_hidden)["pred"]
        loss = torch.nn.functional.mse_loss(pred, target)
        return loss

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        loss = self._forward_mse(batch)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        loss = self._forward_mse(batch)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=1, gamma=self.lr_decay
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


# ------------------------------------------------------------------
# Main model
# ------------------------------------------------------------------


class ScGPTModel(BaseModel):
    """scGPT fine-tuned for perturbation prediction.

    Parameters
    ----------
    scgpt_checkpoint_path
        Path to directory containing ``best_model.pt``, ``vocab.json``,
        ``args.json``.
    scgpt_vocab_path
        Path to ``vocab.json`` (default: inferred from checkpoint dir).
    split_json_path
        Path to the fold-split JSON file.
    split_id
        Which fold to use.
    control_label
        Control-cell label in ``perturbation_key`` column.
    perturbation_key
        AnnData obs column containing perturbation labels.
    batch_size
        Training batch size.
    max_epochs
        Maximum training epochs.
    learning_rate
        Fine-tuning learning rate.
    lr_decay
        Per-epoch LR decay factor (StepLR gamma).
    use_pseudobulk
        Whether to use pseudobulk targets.
    degs_cache_dir
        Cache directory for precomputed DEGs.
    """

    def __init__(
        self,
        modality: str = "transcriptomics",
        scgpt_checkpoint_path: str = "/hpc/projects/icd.fast.ops/multpert/scgpt/whole_human",
        scgpt_vocab_path: str | None = None,
        split_json_path: str | None = None,
        split_id: int = 0,
        control_label: str = "control",
        perturbation_key: str = "perturbation",
        batch_key: str | None = "Batch",
        batch_size: int = 64,
        max_epochs: int = 20,
        learning_rate: float = 1e-4,
        lr_decay: float = 0.9,
        accelerator: str = "auto",
        devices: str = "auto",
        log_every_n_steps: int = 20,
        use_pseudobulk: bool = True,
        z_score: bool = False,
        pseudobulk_batch_column: str = "Batch",
        shift_pseudobulk_datasets: tuple[str, ...] = ("cellxstate",),
        presage_data_root: str | None = (
            "/hpc/projects/icd.fast.ops/multpert/presage/data"
        ),
        degs_cache_dir: str | None = None,
        log_raw_eval_metrics: bool = True,
        strict_split_checks: bool = True,
        pct_train: float = 1.0,
        pct_train_seed: int = 42,
    ) -> None:
        super().__init__(modality=modality)
        self.scgpt_checkpoint_path = Path(scgpt_checkpoint_path)
        self.scgpt_vocab_path = (
            Path(scgpt_vocab_path)
            if scgpt_vocab_path not in (None, "None", "")
            else self.scgpt_checkpoint_path / "vocab.json"
        )
        self.split_json_path = (
            Path(str(split_json_path))
            if split_json_path not in (None, "")
            else None
        )
        self.split_id = int(split_id)
        self.control_label = control_label
        self.perturbation_key = perturbation_key
        self.batch_key = (
            str(batch_key) if batch_key not in (None, "", "None") else None
        )
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.learning_rate = float(learning_rate)
        self.lr_decay = float(lr_decay)
        self.accelerator = accelerator
        self.devices = devices
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self.use_pseudobulk = bool(use_pseudobulk)
        self.z_score = bool(z_score)
        self.pseudobulk_batch_column = pseudobulk_batch_column
        self.shift_pseudobulk_datasets = tuple(shift_pseudobulk_datasets)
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

        self._scgpt_model: torch.nn.Module | None = None
        self._vocab: _SimpleGeneVocab | None = None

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

    def _subset_for_split(
        self, adata: ad.AnnData, split_perts: list[str]
    ) -> ad.AnnData:
        """Subset AnnData to cells in a given split + controls."""
        split_set = {
            normalize_perturbation_label(p, self.control_label)
            for p in split_perts
        }
        split_set.discard(self.control_label)
        mask = adata.obs[self.perturbation_key].isin(
            split_set | {self.control_label}
        )
        out = adata[mask].copy()
        if out.n_obs == 0:
            raise ValueError("Split produced an empty AnnData subset.")
        return out

    def _load_scgpt_model(
        self, vocab: _SimpleGeneVocab
    ) -> torch.nn.Module:
        """Instantiate TransformerModel from pretrained checkpoint."""
        args_file = self.scgpt_checkpoint_path / "args.json"
        model_file = self.scgpt_checkpoint_path / "best_model.pt"
        if not model_file.exists():
            # Try alternative name
            model_file = self.scgpt_checkpoint_path / "model.pt"
        if not model_file.exists():
            raise FileNotFoundError(
                f"scGPT model file not found in {self.scgpt_checkpoint_path}"
            )
        if not args_file.exists():
            raise FileNotFoundError(
                f"scGPT args.json not found in {self.scgpt_checkpoint_path}"
            )

        with open(args_file) as f:
            model_configs = json.load(f)

        # Ensure special tokens exist
        special_tokens = ["<pad>", "<cls>", "<eoc>"]
        for tok in special_tokens:
            if tok not in vocab:
                vocab.append_token(tok)
        vocab.set_default_index(vocab["<pad>"])

        TransformerModel = _import_scgpt_model()

        model = TransformerModel(
            ntoken=len(vocab),
            d_model=model_configs["embsize"],
            nhead=model_configs["nheads"],
            d_hid=model_configs["d_hid"],
            nlayers=model_configs["nlayers"],
            nlayers_cls=model_configs.get("n_layers_cls", 3),
            n_cls=1,
            vocab=vocab,
            dropout=model_configs.get("dropout", 0.2),
            pad_token=model_configs.get("pad_token", "<pad>"),
            pad_value=model_configs.get("pad_value", 0),
            do_mvc=False,
            do_dab=False,
            use_batch_labels=False,
            domain_spec_batchnorm=False,
            explicit_zero_prob=False,
            use_fast_transformer=False,
            pre_norm=False,
        )

        device = torch.device("cpu")
        state_dict = torch.load(str(model_file), map_location=device)
        _load_pretrained_weights(model, state_dict)
        return model

    def _predict_matrix(
        self,
        dataset: _ScGPTDataset,
        device: torch.device,
    ) -> np.ndarray:
        """Predict delta expression for all samples in a dataset.

        Returns full gene-space array ``(n_samples, n_all_genes)`` with
        non-vocab genes filled with the training-set mean delta.
        """
        if self._scgpt_model is None:
            raise ValueError("Model not trained.")
        self._scgpt_model.to(device)
        self._scgpt_model.eval()
        loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False, drop_last=False
        )
        preds_vocab: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                gene_ids = batch["gene_ids"].to(device)
                values = batch["values"].to(device)
                src_key_padding_mask = gene_ids.eq(
                    self._scgpt_model.encoder.embedding.padding_idx
                )
                transformer_output = self._scgpt_model._encode(
                    gene_ids,
                    values,
                    src_key_padding_mask=src_key_padding_mask,
                )
                gene_hidden = transformer_output[:, 1:, :]
                pred = self._scgpt_model.decoder(gene_hidden)["pred"]
                preds_vocab.append(pred.cpu().numpy())

        if not preds_vocab:
            return np.zeros(
                (0, len(dataset.var_names)), dtype=np.float32
            )
        preds_vocab_arr = np.concatenate(preds_vocab, axis=0).astype(np.float32)

        # Expand predictions to full gene space
        n_samples = preds_vocab_arr.shape[0]
        n_genes = len(dataset.var_names)
        full_preds = np.zeros((n_samples, n_genes), dtype=np.float32)

        # Fill vocab genes with model predictions
        full_preds[:, dataset.vocab_indices] = preds_vocab_arr

        # Fill non-vocab genes with training-set mean delta
        if hasattr(self, "_train_mean_delta") and self._train_mean_delta is not None:
            non_vocab = ~dataset.vocab_mask
            full_preds[:, non_vocab] = self._train_mean_delta[non_vocab]

        return full_preds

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
        """Fine-tune scGPT, predict, evaluate, return metrics."""
        del data_path, perturbation_key, context_key, train_ratio, val_ratio
        del test_ratio, n_cells, counts_layer, accelerator, devices
        del save_representations

        if datamodule is None:
            raise ValueError("ScGPTModel requires an external datamodule.")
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
            k: _normalize_labels(v, self.control_label)
            for k, v in fold_splits.items()
        }
        if self.pct_train < 1.0:
            rng = np.random.RandomState(self.pct_train_seed)
            train_all = fold_splits["train"]
            n_keep = max(1, int(len(train_all) * self.pct_train))
            fold_splits["train"] = sorted(
                rng.choice(train_all, size=n_keep, replace=False)
            )
            log.info(
                "[ScGPT] pct_train=%.2f: subsampled %d -> %d train perturbations",
                self.pct_train,
                len(train_all),
                len(fold_splits["train"]),
            )
        _validate_split_disjointness(
            fold_splits=fold_splits, strict=self.strict_split_checks
        )
        log.info("[ScGPT] fold=%d", fold_id)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        # -- load AnnData + build logFC ground truth --
        adata = self._prepare_adata_from_datamodule(datamodule=datamodule)
        dataset_name = str(getattr(datamodule, "dataset", "presage"))
        log.info(
            "[ScGPT] AnnData: n_obs=%d n_vars=%d",
            adata.n_obs,
            adata.n_vars,
        )

        # -- build pseudobulk datasets per split --
        train_adata = self._subset_for_split(adata, fold_splits["train"])
        val_adata = self._subset_for_split(adata, fold_splits["val"])
        test_adata = self._subset_for_split(adata, fold_splits["test"])

        train_scperturb = _LocalScPerturbData(
            train_adata,
            dataset_name=dataset_name,
            perturb_field=self.perturbation_key,
            control_key=self.control_label,
            use_pseudobulk=self.use_pseudobulk,
            z_score=self.z_score,
            batch_column=self.pseudobulk_batch_column,
            shift_pseudobulk_datasets=self.shift_pseudobulk_datasets,
        )
        val_scperturb = _LocalScPerturbData(
            val_adata,
            dataset_name=dataset_name,
            perturb_field=self.perturbation_key,
            control_key=self.control_label,
            use_pseudobulk=self.use_pseudobulk,
            z_score=self.z_score,
            batch_column=self.pseudobulk_batch_column,
            shift_pseudobulk_datasets=self.shift_pseudobulk_datasets,
        )
        test_scperturb = _LocalScPerturbData(
            test_adata,
            dataset_name=dataset_name,
            perturb_field=self.perturbation_key,
            control_key=self.control_label,
            use_pseudobulk=self.use_pseudobulk,
            z_score=self.z_score,
            batch_column=self.pseudobulk_batch_column,
            shift_pseudobulk_datasets=self.shift_pseudobulk_datasets,
        )

        # -- load scGPT vocab + model --
        vocab = _SimpleGeneVocab.from_file(self.scgpt_vocab_path)
        self._vocab = vocab

        special_tokens = ["<pad>", "<cls>", "<eoc>"]
        for tok in special_tokens:
            if tok not in vocab:
                vocab.append_token(tok)
        vocab.set_default_index(vocab["<pad>"])
        cls_id = vocab["<cls>"]
        pad_id = vocab["<pad>"]

        train_ds = _ScGPTDataset(train_scperturb, vocab, cls_id, pad_id)
        val_ds = _ScGPTDataset(val_scperturb, vocab, cls_id, pad_id)
        test_ds = _ScGPTDataset(test_scperturb, vocab, cls_id, pad_id)

        # Store training mean delta for non-vocab gene imputation
        self._train_mean_delta = np.mean(
            train_scperturb.X, axis=0
        ).astype(np.float32)

        scgpt_model = self._load_scgpt_model(vocab)
        self._scgpt_model = scgpt_model

        # -- train --
        n_epochs = int(max_epochs or self.max_epochs)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        best_ckpt_path = output_dir / "best_checkpoint.ckpt"

        if best_ckpt_path.exists():
            log.info("Found existing checkpoint, skipping training: %s", best_ckpt_path)
            lit_model = _ScGPTLitWrapper(
                scgpt_model, self.learning_rate, self.lr_decay
            )
            ckpt = torch.load(str(best_ckpt_path), map_location=device)
            lit_model.load_state_dict(ckpt["state_dict"])
            global_step = ckpt.get("global_step", 0)
            best_val_loss = None
            for cb_key, cb_val in ckpt.get("callbacks", {}).items():
                if "val/loss" in cb_key:
                    best_val_loss = cb_val.get("best_model_score")
                    break
            if best_val_loss is not None:
                best_val_loss = float(best_val_loss)
        else:
            lit_model = _ScGPTLitWrapper(
                scgpt_model, self.learning_rate, self.lr_decay
            )
            checkpoint_cb = ModelCheckpoint(
                monitor="val/loss",
                mode="min",
                save_top_k=1,
                dirpath=str(output_dir),
                filename="best_checkpoint",
            )
            train_loader = DataLoader(
                train_ds,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=0,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=self.batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=0,
            )
            trainer = pl.Trainer(
                max_epochs=n_epochs,
                callbacks=[checkpoint_cb],
                accelerator="auto",
                logger=logger if logger is not None else False,
                log_every_n_steps=self.log_every_n_steps,
                enable_progress_bar=True,
            )
            trainer.fit(
                lit_model,
                train_dataloaders=train_loader,
                val_dataloaders=val_loader,
            )

            # Restore best checkpoint
            if checkpoint_cb.best_model_path:
                ckpt = torch.load(
                    checkpoint_cb.best_model_path, map_location=device
                )
                lit_model.load_state_dict(ckpt["state_dict"])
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

        # Extract the underlying scGPT module from Lightning wrapper
        self._scgpt_model = lit_model.model

        # Free training objects
        del lit_model
        torch.cuda.empty_cache()
        gc.collect()

        # -- build ground-truth logFC for evaluation --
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
        gene_index: dict[str, int] = {
            p: i for i, p in enumerate(pert_labels.tolist())
        }
        gene_names = adata_logfc.var_names.astype(str).tolist()

        # -- predict --
        val_preds = self._predict_matrix(val_ds, device=device)
        val_tgts = np.asarray(val_ds.X, dtype=np.float32)
        val_keys = np.asarray(val_ds.perturb_keys, dtype=object)

        test_preds = self._predict_matrix(test_ds, device=device)
        test_tgts = np.asarray(test_ds.X, dtype=np.float32)
        test_keys = np.asarray(test_ds.perturb_keys, dtype=object)

        # -- PRESAGE evaluator --
        deg_cache_dir = self.degs_cache_dir or (logs_dir / "scgpt_degs")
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
        log.info("[ScGPT] val summary: %s", val_summary)
        log.info("[ScGPT] test summary: %s", test_summary)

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
                self._build_metric_log_payload(
                    prefix="test_raw", metrics=test_raw
                )
            )
        if val_log:
            self._log_metrics(logger, val_log, step=global_step)
        if test_log:
            self._log_metrics(logger, test_log, step=global_step)

        # -- write JSON files --
        val_metrics_path = logs_dir / "scgpt_val_metrics.json"
        test_metrics_path = logs_dir / "scgpt_test_metrics.json"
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
            "final_epoch": n_epochs,
            "best_val_loss": best_val_loss,
            "presage_val_metrics": val_summary,
            "presage_test_metrics": test_summary,
            "presage_val_metrics_file": str(val_metrics_path),
            "presage_test_metrics_file": str(test_metrics_path),
        }

    # -- BaseModel stubs -----------------------------------------------

    def forward(
        self, x: torch.Tensor, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        del kwargs
        return {"output": x, "embedding": x}

    def get_representation(
        self, x: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        del kwargs
        return x

    def compute_loss(
        self, batch: dict[str, torch.Tensor], training: bool = True
    ) -> dict[str, torch.Tensor]:
        del training
        return {"loss": batch.get("loss", torch.tensor(0.0))}

    def save_checkpoint(
        self, dir_path: str | Path, overwrite: bool = True
    ) -> None:
        dir_path = Path(dir_path)
        if dir_path.exists() and not overwrite:
            raise FileExistsError(f"Checkpoint path exists: {dir_path}")
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        if self._scgpt_model is not None:
            torch.save(self._scgpt_model.state_dict(), dir_path)
        else:
            dir_path.write_text(
                json.dumps({"model": "ScGPTModel"}, indent=2),
                encoding="utf-8",
            )
