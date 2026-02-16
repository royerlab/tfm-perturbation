"""SCLDM model wrapper for transcriptomics data."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import torch

from ops_multi_modal.models.base import BaseModel
from ops_multi_modal.utils import (
    filter_min_samples,
    make_stratify_labels,
    maybe_subsample,
    stratified_train_val_test_split,
)

_SCLDM_IMPORT_ERROR: ImportError | None

try:
    import pytorch_lightning as pl  # noqa: I001
    from scldm._utils import process_inference_output, wsd_schedule  # type: ignore[import-untyped]
    from scldm.datamodule import DataModule  # type: ignore[import-untyped]
    from scldm.encoder import VocabularyEncoderSimplified  # type: ignore[import-untyped]
    from scldm.layers import InputTransformerVAE  # type: ignore[import-untyped]
    from scldm.models import LatentDiffusion, VAE  # type: ignore[import-untyped]
    from scldm.nnets import Decoder, DiT, Encoder  # type: ignore[import-untyped]
    from scldm.optimizers import AdamWLegacy  # type: ignore[import-untyped]
    from scldm.stochastic_layers import NegativeBinomialTransformerLayer  # type: ignore[import-untyped]
    from scldm.transport import create_transport  # type: ignore[import-untyped]
    from scldm.vae import TransformerVAE  # type: ignore[import-untyped]
except ImportError as exc:  # pragma: no cover - handled at runtime if deps missing
    pl = None  # type: ignore[assignment]
    _SCLDM_IMPORT_ERROR = exc
else:
    _SCLDM_IMPORT_ERROR = None


class _RuntimeVocabularyEncoder:
    """Minimal runtime encoder built directly from AnnData."""

    def __init__(self, adata: ad.AnnData, perturbation_key: str) -> None:
        genes = adata.var_names.astype(str).to_numpy()
        categories = adata.obs[perturbation_key].astype("category").cat.categories.astype(str)
        self.mask_token_idx = 0
        self.class_vocab_sizes = {perturbation_key: len(categories)}
        self.classes2idx = {
            perturbation_key: {label: i for i, label in enumerate(categories.tolist())}
        }
        self._gene_token2idx = {
            token: idx for idx, token in enumerate(["<MASK>"] + genes.tolist())
        }
        self.gene_tokens_idx = list(range(1, len(genes) + 1))
        self.n_genes = len(genes)

    def encode_genes(self, tokens: list[str] | np.ndarray) -> np.ndarray:
        return np.asarray(
            [self._gene_token2idx.get(str(token), self.mask_token_idx) for token in tokens],
            dtype=np.int64,
        )


def _flow_schedule(
    step: int,
    final_lr_factor: float,
    num_warmup_steps: int | None,
    init_div_factor: float,
    fract_decay: float,
    decay_type: str,
) -> float:
    num_warmup_steps = num_warmup_steps or 0
    return wsd_schedule(
        step,
        final_lr_factor=final_lr_factor,
        num_warmup_steps=num_warmup_steps,
        init_div_factor=init_div_factor,
        fract_decay=fract_decay,
        decay_type=decay_type,
    )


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
        vae_ckpt_path: str | None = None,
        flow_max_epochs: int = 100,
        flow_batch_size: int = 128,
        flow_test_batch_size: int = 128,
        flow_num_workers: int = 4,
        flow_dit: dict[str, Any] | None = None,
        flow_transport: dict[str, Any] | None = None,
        flow_optimizer: dict[str, Any] | None = None,
        flow_scheduler: dict[str, Any] | None = None,
        flow_ema: dict[str, Any] | None = None,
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
        self.vae_ckpt_path = vae_ckpt_path
        self.flow_max_epochs = flow_max_epochs
        self.flow_batch_size = flow_batch_size
        self.flow_test_batch_size = flow_test_batch_size
        self.flow_num_workers = flow_num_workers
        self.flow_dit = flow_dit or {}
        self.flow_transport = flow_transport or {}
        self.flow_optimizer = flow_optimizer or {}
        self.flow_scheduler = flow_scheduler or {}
        self.flow_ema = flow_ema or {}

        self._module: VAE | None = None
        self._diffusion_module: LatentDiffusion | None = None
        self._datamodule: Any | None = None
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

    def _build_diffusion_module(
        self,
        vae_model: TransformerVAE,
        vocab_encoder: VocabularyEncoderSimplified,
        num_training_steps: int,
    ) -> LatentDiffusion:
        diffusion_model = DiT(
            n_embed=self.flow_dit.get("n_embed", 256),
            n_embed_input=self.n_embed_latent,
            seq_len=self.n_inducing_points,
            n_layer=self.flow_dit.get("n_layer", 8),
            n_head=self.flow_dit.get("n_head", 8),
            dropout=self.flow_dit.get("dropout", 0.0),
            bias=self.flow_dit.get("bias", True),
            norm_layer=self.flow_dit.get("norm_layer", "layernorm"),
            multiple_of=self.flow_dit.get("multiple_of", 4),
            layernorm_eps=self.layernorm_eps,
            class_vocab_sizes=vocab_encoder.class_vocab_sizes,
            cfg_dropout_prob=self.flow_dit.get("cfg_dropout_prob", 0.8),
            condition_strategy=self.flow_dit.get(
                "condition_strategy", "mutually_exclusive"
            ),
            pretrained_class_embeddings=self.flow_dit.get(
                "pretrained_class_embeddings", None
            ),
        )
        transport = create_transport(
            path_type=self.flow_transport.get("path_type", "Linear"),
            prediction=self.flow_transport.get("prediction", "velocity"),
            loss_weight=self.flow_transport.get("loss_weight", "velocity"),
            train_eps=self.flow_transport.get("train_eps", 1e-5),
            sample_eps=self.flow_transport.get("sample_eps", 1e-5),
        )
        diffusion_optimizer = partial(
            torch.optim.AdamW,
            lr=self.flow_optimizer.get("lr", 5e-4),
            weight_decay=self.flow_optimizer.get("weight_decay", 0.0),
        )
        diffusion_scheduler = wsd_schedule(
            num_training_steps,
            final_lr_factor=self.flow_scheduler.get("final_lr_factor", 0.1),
            num_warmup_steps=self.flow_scheduler.get("num_warmup_steps", 0) or 0,
            init_div_factor=self.flow_scheduler.get("init_div_factor", 100),
            fract_decay=self.flow_scheduler.get("fract_decay", 1.0),
            decay_type=self.flow_scheduler.get("decay_type", "cosine"),
        )
        return LatentDiffusion(
            vae_model=vae_model,
            vae_optimizer=partial(
                AdamWLegacy,
                lr=self.optimizer_lr,
                weight_decay=self.optimizer_weight_decay,
            ),
            diffusion_model=diffusion_model,
            transport=transport,
            diffusion_scheduler=diffusion_scheduler,
            diffusion_optimizer=diffusion_optimizer,
            ema_decay=self.flow_ema.get("decay", 0.9999),
            ema_update_every=self.flow_ema.get("update_every", 10),
            update_after_step=self.flow_ema.get("update_after_step", 10_000),
            allow_different_devices=self.flow_ema.get("allow_different_devices", True),
            use_foreach=self.flow_ema.get("use_foreach", True),
        )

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

    def _build_vocab_encoder_from_adata(
        self, adata: ad.AnnData, perturbation_key: str
    ) -> tuple[Any, int]:
        vocab_encoder = _RuntimeVocabularyEncoder(adata, perturbation_key)
        genes_seq_len = self.genes_seq_len or vocab_encoder.n_genes
        genes_seq_len = min(genes_seq_len, vocab_encoder.n_genes)
        return vocab_encoder, genes_seq_len

    def _reset_datamodule_inference_state(self) -> None:
        if self._datamodule is None:
            return
        if hasattr(self._datamodule, "_adata_inference"):
            self._datamodule._adata_inference = None

    def fit(
        self,
        output_dir: str | Path,
        data_path: str | Path | None = None,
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
        logger: Any | None = None,
        seed: int = 42,
        save_representations: bool = True,
        datamodule: Any | None = None,
    ) -> dict[str, Any]:
        """Fit SCLDM model and save latent representations."""
        self._check_dependencies()

        output_dir = Path(output_dir)
        representation_dir = output_dir / "representations"
        representation_dir.mkdir(parents=True, exist_ok=True)

        if datamodule is None:
            if data_path is None:
                raise ValueError("`data_path` must be provided when datamodule is None.")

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
            labels = make_stratify_labels(
                adata, perturbation_key=perturbation_key, context_key=context_key
            )
            adata = filter_min_samples(adata, labels, min_samples)
            adata = maybe_subsample(adata, n_cells, seed)
            labels = make_stratify_labels(
                adata, perturbation_key=perturbation_key, context_key=context_key
            )
            adata = filter_min_samples(adata, labels, min_samples)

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
            if adata_attr == "X":
                if hasattr(adata.X, "astype"):
                    adata.X = adata.X.astype("float32")
            else:
                layer = adata.layers[adata_key]
                if hasattr(layer, "astype"):
                    adata.layers[adata_key] = layer.astype("float32")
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
        else:
            if not hasattr(datamodule, "setup"):
                raise TypeError("External datamodule must define setup().")
            datamodule.setup()
            adata = getattr(datamodule, "adata_rna", None)
            if adata is None:
                raise ValueError(
                    "External datamodule must expose loaded RNA data as `adata_rna`."
                )
            adata = adata.copy()
            resolved_key = getattr(datamodule, "perturbation_col", perturbation_key)
            if resolved_key not in adata.obs:
                raise KeyError(
                    f"Missing perturbation_key '{resolved_key}' in adata.obs from datamodule."
                )
            perturbation_key = resolved_key
            if not adata.obs[perturbation_key].dtype.name.startswith("category"):
                adata.obs[perturbation_key] = adata.obs[perturbation_key].astype(
                    "category"
                )
            vocab_encoder, genes_seq_len = self._build_vocab_encoder_from_adata(
                adata, perturbation_key
            )
            if hasattr(datamodule, "set_vocabulary_encoder"):
                datamodule.set_vocabulary_encoder(vocab_encoder)
            setattr(datamodule, "sample_genes", self.sample_genes)
            setattr(datamodule, "genes_seq_len", genes_seq_len)
            setattr(datamodule, "perturbation_label_key", perturbation_key)
            datamodule.setup()

        train_vae = self.vae_ckpt_path is None
        module = self._build_module(vocab_encoder.n_genes)
        vae_trainer = pl.Trainer(
            max_epochs=max_epochs or self.max_epochs,
            accelerator=accelerator or self.accelerator,
            devices=devices or self.devices,
            enable_progress_bar=True,
            logger=logger if logger is not None else False,
        )
        if train_vae:
            module.diffusion_model = SimpleNamespace(pretrained_class_embeddings=None)
            vae_trainer.fit(module, datamodule=datamodule)
            vae_ckpt_path = output_dir / "checkpoints" / "scldm_vae.ckpt"
            vae_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            vae_trainer.save_checkpoint(str(vae_ckpt_path))
        else:
            vae_ckpt_path = Path(self.vae_ckpt_path)
            if not vae_ckpt_path.exists():
                raise FileNotFoundError(f"VAE checkpoint not found: {vae_ckpt_path}")
            checkpoint = torch.load(
                vae_ckpt_path, map_location="cpu", weights_only=False
            )
            state_dict = checkpoint.get("state_dict", checkpoint)
            module.load_state_dict(state_dict, strict=True)

        if self.flow_max_epochs > 0:
            try:
                num_training_steps = len(datamodule.train_dataloader())
            except TypeError as exc:
                fallback_steps = self.flow_scheduler.get("num_training_steps")
                if fallback_steps is None:
                    raise TypeError(
                        "Unable to infer num_training_steps for flow scheduler. "
                        "Provide flow_scheduler.num_training_steps in config."
                    ) from exc
                num_training_steps = int(fallback_steps)
            num_training_steps *= self.flow_max_epochs
            diffusion_module = self._build_diffusion_module(
                module.vae_model,
                vocab_encoder,
                num_training_steps=num_training_steps,
            )
            diffusion_trainer = pl.Trainer(
                max_epochs=self.flow_max_epochs,
                accelerator=accelerator or self.accelerator,
                devices=devices or self.devices,
                enable_progress_bar=True,
                logger=logger if logger is not None else False,
            )
            diffusion_trainer.fit(diffusion_module, datamodule=datamodule)
            log_message = "Trained flow-matching stage"
            if train_vae:
                log_message = (
                    "Trained VAE then flow matching. VAE checkpoint: "
                    f"{vae_ckpt_path}"
                )
            print(log_message)
        else:
            diffusion_module = None
            diffusion_trainer = None

        self._module = module
        self._diffusion_module = diffusion_module
        self._datamodule = datamodule
        self._trainer = diffusion_trainer or vae_trainer

        repr_path = None
        if save_representations:
            # Inference on full dataset
            if hasattr(datamodule, "adata_inference"):
                datamodule.adata_inference = adata
                datamodule.setup(stage="predict")
                predictions = vae_trainer.predict(module, datamodule=datamodule)
                if not predictions or all(p is None for p in predictions):
                    raise RuntimeError("No predictions returned from trainer.predict().")
                adata_repr = process_inference_output(predictions, datamodule)
                if "split" not in adata_repr.obs and "split" in adata.obs:
                    adata_repr.obs["split"] = adata.obs["split"].values

                repr_path = representation_dir / "latent_representations.h5ad"
                adata_repr.write_h5ad(repr_path)
                self._reset_datamodule_inference_state()
            else:
                print(
                    "Skipping representation export because datamodule does not "
                    "implement adata_inference/predict interfaces."
                )

        return {
            "final_epoch": max_epochs or self.max_epochs,
            "representation_path": str(repr_path) if repr_path is not None else None,
        }

    def infer(
        self,
        data_path: str | Path,
        perturbation_key: str = "Perturbation",
        context_key: str | list[str] | None = None,
        counts_layer: str | None = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        n_cells: int | None = None,
        seed: int = 42,
        use_test_split: bool = False,
    ) -> ad.AnnData:
        """Run inference and return latent representations."""
        self._check_dependencies()
        if self._module is None or self._trainer is None or self._datamodule is None:
            raise ValueError("Model not trained. Call fit() first.")

        adata = ad.read_h5ad(data_path)
        if use_test_split:
            if perturbation_key not in adata.obs:
                raise KeyError(
                    f"Missing perturbation_key '{perturbation_key}' in adata.obs"
                )
            if not adata.obs[perturbation_key].dtype.name.startswith("category"):
                adata.obs[perturbation_key] = adata.obs[perturbation_key].astype(
                    "category"
                )

            min_samples = 10
            labels = make_stratify_labels(
                adata, perturbation_key=perturbation_key, context_key=context_key
            )
            adata = filter_min_samples(adata, labels, min_samples)
            adata = maybe_subsample(adata, n_cells, seed)
            labels = make_stratify_labels(
                adata, perturbation_key=perturbation_key, context_key=context_key
            )
            adata = filter_min_samples(adata, labels, min_samples)

            adata = stratified_train_val_test_split(
                adata,
                perturbation_key=perturbation_key,
                context_key=context_key,
                train_size=train_ratio,
                val_size=val_ratio,
                test_size=test_ratio,
                seed=seed,
            )
            adata = adata[adata.obs["split"] == "test"].copy()

        datamodule = self._datamodule
        trainer = self._trainer
        module = self._module
        datamodule.adata_inference = adata
        datamodule.setup(stage="predict")
        predictions = trainer.predict(module, datamodule=datamodule)
        if not predictions or all(p is None for p in predictions):
            raise RuntimeError("No predictions returned from trainer.predict().")
        adata_repr = process_inference_output(predictions, datamodule)
        self._reset_datamodule_inference_state()
        return adata_repr

    def generate_test(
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
        seed: int = 42,
        n_samples_per_class: int = 10,
        timesteps: int = 50,
        guidance_weight: float | None = None,
    ) -> ad.AnnData:
        """Generate samples conditioned on test-set perturbations."""
        self._check_dependencies()
        if self._diffusion_module is None:
            raise ValueError("Flow-matching model not trained.")
        output_dir = Path(output_dir)
        train_path = output_dir / "scldm_data" / "train.h5ad"
        test_path = output_dir / "scldm_data" / "test.h5ad"
        if not train_path.exists() or not test_path.exists():
            adata = ad.read_h5ad(data_path)
            if perturbation_key not in adata.obs:
                raise KeyError(
                    f"Missing perturbation_key '{perturbation_key}' in adata.obs"
                )
            if not adata.obs[perturbation_key].dtype.name.startswith("category"):
                adata.obs[perturbation_key] = adata.obs[
                    perturbation_key
                ].astype("category")
            labels = make_stratify_labels(
                adata, perturbation_key=perturbation_key, context_key=context_key
            )
            min_samples = 10
            adata = filter_min_samples(adata, labels, min_samples)
            adata = maybe_subsample(adata, n_cells, seed)
            labels = make_stratify_labels(
                adata, perturbation_key=perturbation_key, context_key=context_key
            )
            adata = filter_min_samples(adata, labels, min_samples)
            adata = stratified_train_val_test_split(
                adata,
                perturbation_key=perturbation_key,
                context_key=context_key,
                train_size=train_ratio,
                val_size=val_ratio,
                test_size=test_ratio,
                seed=seed,
            )
            self._resolve_counts_layer(adata, counts_layer)
            train_path, test_path = self._write_split_adata(adata, output_dir)
        vocab_encoder, genes_seq_len = self._build_vocab_encoder(
            train_path, perturbation_key
        )
        test_adata = ad.read_h5ad(test_path)
        test_labels = (
            test_adata.obs[perturbation_key].astype(str).unique().tolist()
        )
        if not test_labels:
            raise ValueError("No test labels available for generation.")
        label_map = vocab_encoder.classes2idx[perturbation_key]
        label_repeats = [
            label
            for label in test_labels
            for _ in range(n_samples_per_class)
        ]
        try:
            label_indices = [label_map[label] for label in label_repeats]
        except KeyError as exc:
            raise ValueError(f"Unknown test label for generation: {exc}") from exc
        device = next(self._diffusion_module.parameters()).device
        condition = {
            perturbation_key: torch.tensor(label_indices, device=device)
        }
        if guidance_weight is None:
            guidance_cfg = None
        else:
            guidance_cfg = {perturbation_key: float(guidance_weight)}
        gene_tokens = vocab_encoder.gene_tokens_idx[:genes_seq_len]
        genes = torch.tensor(gene_tokens, device=device).unsqueeze(0).repeat(
            len(label_indices), 1
        )
        counts, _ = self._diffusion_module.sample(
            condition=condition,
            guidance_weight=guidance_cfg,
            batch_size=len(label_indices),
            genes=genes,
            timesteps=timesteps,
        )
        if counts.shape[0] == len(label_indices):
            conditional_counts = counts.cpu().numpy()
        elif counts.shape[0] == 2 * len(label_indices):
            conditional_counts = counts[len(label_indices) :].cpu().numpy()
        else:
            raise ValueError(
                "Unexpected generated counts shape: "
                f"{tuple(counts.shape)} for {len(label_indices)} labels."
            )
        obs = {
            perturbation_key: label_repeats,
            "split": ["generated_test"] * len(label_repeats),
        }
        adata_gen = ad.AnnData(X=conditional_counts, obs=obs)
        adata_gen.var_names = list(vocab_encoder.genes[:genes_seq_len])
        return adata_gen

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
        if x.ndim != 2:
            raise ValueError("Expected counts with shape (n_cells, n_genes).")
        if genes.ndim != 2 or genes.shape[0] != x.shape[0]:
            raise ValueError("genes must be 2D and match the batch size of counts.")
        if library_size.shape[0] != x.shape[0]:
            raise ValueError("library_size must match the batch size of counts.")
        z = self._module.vae_model.encode(
            counts=x,
            genes=genes,
            counts_subset=counts_subset,
            genes_subset=genes_subset,
        )
        if z.ndim == 3:
            z = z.flatten(start_dim=1)
        return cast(torch.Tensor, z)

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Return number of parameters in the underlying SCLDM module."""
        if self._module is None:
            return 0
        if trainable_only:
            return sum(p.numel() for p in self._module.parameters() if p.requires_grad)
        return sum(p.numel() for p in self._module.parameters())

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
