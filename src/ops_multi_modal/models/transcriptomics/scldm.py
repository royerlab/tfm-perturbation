"""SCLDM model wrapper for transcriptomics data."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, cast

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import torch

from ops_multi_modal.models.base import BaseModel
from ops_multi_modal.utils import make_stratify_labels, stratified_train_val_test_split

_SCLDM_IMPORT_ERROR: ImportError | None

try:
    import pytorch_lightning as pl
    from scldm._utils import (  # type: ignore[import-not-found]
        process_inference_output,
    )
    from scldm.datamodule import DataModule  # type: ignore[import-not-found]
    from scldm.encoder import (  # type: ignore[import-not-found]
        VocabularyEncoderSimplified,
    )
    from scldm.layers import InputTransformerVAE  # type: ignore[import-not-found]
    from scldm.models import VAE  # type: ignore[import-not-found]
    from scldm.nnets import Decoder, Encoder  # type: ignore[import-not-found]
    from scldm.optimizers import AdamWLegacy  # type: ignore[import-not-found]
    from scldm.stochastic_layers import (  # type: ignore[import-not-found]
        NegativeBinomialTransformerLayer,
    )
    from scldm.vae import TransformerVAE  # type: ignore[import-not-found]
except ImportError as exc:  # pragma: no cover - handled at runtime if deps missing
    pl = None  # type: ignore[assignment]
    _SCLDM_IMPORT_ERROR = exc
else:
    _SCLDM_IMPORT_ERROR = None


class SCLDMModel(BaseModel):
    """SCLDM model wrapper for gene expression embedding.

    Wraps the SCLDM TransformerVAE to conform to the benchmarking interface.
    """

    def __init__(
        self,
        n_layer: int = 8,
        n_inducing_points: int = 16,
        n_embed: int = 32,
        n_embed_latent: int = 16,
        n_head: int = 8,
        n_head_cross: int = 4,
        dropout: float = 0.0,
        bias: bool = False,
        multiple_of: int = 4,
        layernorm_eps: float = 1e-8,
        norm_layer: str = "layernorm",
        positional_encoding: bool = True,
        shared_theta: bool = True,
        shared_embedding: bool = True,
        use_adaln: bool = False,
        agg_func: str = "log1p",
        condition_strategy: str = "mutually_exclusive",
        genes_seq_len: int | None = None,
        sample_genes: str = "none",
        batch_size: int = 128,
        test_batch_size: int = 256,
        num_workers: int = 4,
        max_epochs: int = 100,
        accelerator: str = "auto",
        devices: str = "auto",
        optimizer_lr: float = 1e-3,
        optimizer_weight_decay: float = 0.0,
        optimizer_betas: tuple[float, float] = (0.9, 0.95),
        modality: str = "transcriptomics",
    ) -> None:
        super().__init__(modality=modality)

        self.n_layer = n_layer
        self.n_inducing_points = n_inducing_points
        self.n_embed = n_embed
        self.n_embed_latent = n_embed_latent
        self.n_head = n_head
        self.n_head_cross = n_head_cross
        self.dropout = dropout
        self.bias = bias
        self.multiple_of = multiple_of
        self.layernorm_eps = layernorm_eps
        self.norm_layer = norm_layer
        self.positional_encoding = positional_encoding
        self.shared_theta = shared_theta
        self.shared_embedding = shared_embedding
        self.use_adaln = use_adaln
        self.agg_func = agg_func
        self.condition_strategy = condition_strategy
        self.genes_seq_len = genes_seq_len
        self.sample_genes = sample_genes
        self.batch_size = batch_size
        self.test_batch_size = test_batch_size
        self.num_workers = num_workers
        self.max_epochs = max_epochs
        self.accelerator = accelerator
        self.devices = devices
        self.optimizer_lr = optimizer_lr
        self.optimizer_weight_decay = optimizer_weight_decay
        self.optimizer_betas = optimizer_betas

        self._module: VAE | None = None
        self._datamodule: DataModule | None = None
        self._trainer: pl.Trainer | None = None

    def _check_dependencies(self) -> None:
        if _SCLDM_IMPORT_ERROR is not None:
            raise ImportError(
                "SCLDMModel requires scldm and pytorch-lightning dependencies. "
                "Install scldm and its dependencies (including cellarium-ml)."
            ) from _SCLDM_IMPORT_ERROR

    def _build_module(self, n_genes: int) -> VAE:
        encoder = Encoder(
            n_layer=self.n_layer,
            n_inducing_points=self.n_inducing_points,
            n_embed=self.n_embed,
            n_embed_latent=self.n_embed_latent,
            n_head=self.n_head,
            n_head_cross=self.n_head_cross,
            dropout=self.dropout,
            bias=self.bias,
            multiple_of=self.multiple_of,
            layernorm_eps=self.layernorm_eps,
            norm_layer=self.norm_layer,
            positional_encoding=self.positional_encoding,
        )
        decoder = Decoder(
            n_genes=n_genes,
            n_embed=self.n_embed,
            n_embed_latent=self.n_embed_latent,
            n_head=self.n_head,
            n_head_cross=self.n_head_cross,
            n_layer=self.n_layer,
            n_inducing_points=self.n_inducing_points,
            dropout=self.dropout,
            bias=self.bias,
            multiple_of=self.multiple_of,
            layernorm_eps=self.layernorm_eps,
            norm_layer=self.norm_layer,
            shared_embedding=self.shared_embedding,
            use_adaln=self.use_adaln,
        )
        decoder_head = NegativeBinomialTransformerLayer(
            n_genes=n_genes,
            shared_theta=self.shared_theta,
            n_embed=self.n_embed,
            norm_layer=self.norm_layer,
            layernorm_eps=self.layernorm_eps,
        )
        input_layer = InputTransformerVAE(
            n_genes=n_genes,
            n_embed=self.n_embed,
            agg_func=self.agg_func,
        )
        vae_model = TransformerVAE(
            encoder=encoder,
            decoder=decoder,
            decoder_head=decoder_head,
            input_layer=input_layer,
        )
        optimizer = partial(
            AdamWLegacy,
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
            betas=self.optimizer_betas,
        )
        return VAE(
            vae_model=vae_model,
            vae_optimizer=optimizer,
            vae_scheduler=None,
        )

    def _filter_low_count_labels(
        self,
        adata: ad.AnnData,
        perturbation_key: str,
        context_key: str | list[str] | None,
        min_samples: int,
    ) -> ad.AnnData:
        labels = make_stratify_labels(
            adata, perturbation_key=perturbation_key, context_key=context_key
        )
        unique_labels, label_counts = np.unique(labels, return_counts=True)
        valid_labels = unique_labels[label_counts >= min_samples]
        n_removed = len(adata) - np.isin(labels, valid_labels).sum()
        if n_removed > 0:
            adata = adata[np.isin(labels, valid_labels)].copy()
        return adata

    def _maybe_subsample(
        self, adata: ad.AnnData, n_cells: int | None, seed: int
    ) -> ad.AnnData:
        if n_cells is None or n_cells >= len(adata):
            return adata
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(adata), size=n_cells, replace=False)
        return adata[idx].copy()

    def _resolve_counts_layer(
        self, adata: ad.AnnData, counts_layer: str | None
    ) -> tuple[str, str | None]:
        adata_attr = "X"
        adata_key = None
        if counts_layer is None:
            return adata_attr, adata_key
        if counts_layer not in adata.layers:
            adata.layers[counts_layer] = adata.X.copy()
        return "layers", counts_layer

    def _write_split_adata(
        self, adata: ad.AnnData, output_dir: Path
    ) -> tuple[Path, Path]:
        data_dir = output_dir / "scldm_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        train_adata = adata[adata.obs["split"] == "train"].copy()
        test_adata = adata[adata.obs["split"] == "test"].copy()
        train_path = data_dir / "train.h5ad"
        test_path = data_dir / "test.h5ad"
        train_adata.write_h5ad(train_path)
        test_adata.write_h5ad(test_path)
        return train_path, test_path

    def _build_vocab_encoder(
        self, train_path: Path, perturbation_key: str
    ) -> tuple[VocabularyEncoderSimplified, int]:
        train_adata = ad.read_h5ad(train_path)
        categories = train_adata.obs[perturbation_key].cat.categories
        class_vocab_sizes = {perturbation_key: len(categories)}
        vocab_encoder = VocabularyEncoderSimplified(
            adata_path=train_path,
            class_vocab_sizes=class_vocab_sizes,
            mask_token="<MASK>",
            mask_token_idx=0,
            n_genes=len(train_adata.var_names),
            condition_strategy=self.condition_strategy,
            metadata_genes=None,
            metadata_json=None,
        )
        genes_seq_len = self.genes_seq_len or vocab_encoder.n_genes
        genes_seq_len = min(genes_seq_len, vocab_encoder.n_genes)
        return vocab_encoder, genes_seq_len

    def fit(
        self,
        data_path: str | Path,
        output_dir: str | Path,
        perturbation_key: str = "Perturbation",
        context_key: str | list[str] | None = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        n_cells: int | None = None,
        counts_layer: str | None = None,
        max_epochs: int | None = None,
        accelerator: str | None = None,
        devices: str | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Fit SCLDM model and save latent representations."""
        self._check_dependencies()

        output_dir = Path(output_dir)
        representation_dir = output_dir / "representations"
        representation_dir.mkdir(parents=True, exist_ok=True)

        # Load data
        adata = ad.read_h5ad(data_path)
        if perturbation_key not in adata.obs:
            raise KeyError(
                f"Missing perturbation_key '{perturbation_key}' in adata.obs"
            )

        if not adata.obs[perturbation_key].dtype.name.startswith("category"):
            adata.obs[perturbation_key] = adata.obs[perturbation_key].astype(
                "category"
            )

        min_samples = 10
        adata = self._filter_low_count_labels(
            adata, perturbation_key, context_key, min_samples
        )
        adata = self._maybe_subsample(adata, n_cells, seed)
        adata = self._filter_low_count_labels(
            adata, perturbation_key, context_key, min_samples
        )

        # Stratified split
        adata = stratified_train_val_test_split(
            adata,
            perturbation_key=perturbation_key,
            context_key=context_key,
            train_size=train_ratio,
            val_size=val_ratio,
            test_size=test_ratio,
            seed=seed,
        )

        adata_attr, adata_key = self._resolve_counts_layer(adata, counts_layer)
        train_path, test_path = self._write_split_adata(adata, output_dir)
        vocab_encoder, genes_seq_len = self._build_vocab_encoder(
            train_path, perturbation_key
        )

        datamodule = DataModule(
            train_adata_path=train_path,
            test_adata_path=test_path,
            adata_attr=adata_attr,
            adata_key=adata_key,
            vocabulary_encoder=vocab_encoder,
            batch_size=self.batch_size,
            test_batch_size=self.test_batch_size,
            num_workers=self.num_workers,
            seed=seed,
            sample_genes=self.sample_genes,
            genes_seq_len=genes_seq_len,
            val_as_test=False,
        )
        datamodule.setup()

        module = self._build_module(vocab_encoder.n_genes)
        trainer = pl.Trainer(
            max_epochs=max_epochs or self.max_epochs,
            accelerator=accelerator or self.accelerator,
            devices=devices or self.devices,
            enable_progress_bar=True,
            logger=False,
        )
        trainer.fit(module, datamodule=datamodule)

        self._module = module
        self._datamodule = datamodule
        self._trainer = trainer

        # Inference on full dataset
        datamodule.adata_inference = adata
        datamodule.setup(stage="predict")
        predictions = trainer.predict(module, datamodule=datamodule)
        adata_repr = process_inference_output(predictions, datamodule)
        if "split" not in adata_repr.obs and "split" in adata.obs:
            adata_repr.obs["split"] = adata.obs["split"].values

        repr_path = representation_dir / "latent_representations.h5ad"
        adata_repr.write_h5ad(repr_path)

        return {
            "final_epoch": max_epochs or self.max_epochs,
            "representation_path": str(repr_path),
        }

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Return model outputs with embeddings for compatibility."""
        emb = self.get_representation(x, **kwargs)
        return {"output": emb, "embedding": emb}

    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Return flattened latent embeddings from the SCLDM encoder."""
        if self._module is None:
            raise ValueError("Model not trained. Call fit() first.")
        genes = kwargs.get("genes")
        library_size = kwargs.get("library_size")
        counts_subset = kwargs.get("counts_subset")
        genes_subset = kwargs.get("genes_subset")
        if genes is None or library_size is None:
            raise ValueError("genes and library_size must be provided for SCLDMModel.")
        z = self._module.vae_model.encode(
            counts=x,
            genes=genes,
            counts_subset=counts_subset,
            genes_subset=genes_subset,
        )
        if z.ndim == 3:
            z = z.flatten(start_dim=1)
        return cast(torch.Tensor, z)

    def compute_loss(
        self, batch: dict[str, torch.Tensor], training: bool = True
    ) -> dict[str, torch.Tensor]:
        """Return a placeholder loss for interface compatibility."""
        device = batch["data"].device
        return {"loss": torch.tensor(0.0, device=device)}

    def save_checkpoint(self, dir_path: str | Path, overwrite: bool = True) -> None:
        """Save model weights to a checkpoint path."""
        if self._module is None:
            raise ValueError("No model to save. Call fit() first.")
        dir_path = Path(dir_path)
        if dir_path.exists() and not overwrite:
            raise FileExistsError(f"Checkpoint path exists: {dir_path}")
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._module.state_dict(), dir_path)

    def load_checkpoint(self, dir_path: str | Path, adata: ad.AnnData) -> None:
        """Load model weights from a checkpoint path."""
        self._check_dependencies()
        dir_path = Path(dir_path)
        if not dir_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {dir_path}")
        # Build minimal module based on provided adata
        n_genes = len(adata.var_names)
        self._module = self._build_module(n_genes)
        state_dict = torch.load(dir_path, map_location="cpu")
        self._module.load_state_dict(state_dict)
