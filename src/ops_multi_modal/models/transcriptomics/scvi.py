"""Custom conditional scVI model for gene expression data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import scanpy as sc  # type: ignore[import-untyped]
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ops_multi_modal.models.base import BaseModel
from ops_multi_modal.utils import (
    filter_min_samples,
    make_stratify_labels,
    maybe_subsample,
    stratified_train_val_test_split,
)


@dataclass
class HoldoutSplit:
    train_labels: list[str]
    holdout_labels: list[str]


class CountsDataset(Dataset):
    def __init__(
        self,
        counts: np.ndarray,
        condition_idx: np.ndarray,
        library_size: np.ndarray,
    ) -> None:
        self.counts = torch.from_numpy(counts).float()
        self.condition_idx = torch.from_numpy(condition_idx).long()
        self.library_size = torch.from_numpy(library_size).float()

    def __len__(self) -> int:
        return self.counts.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "counts": self.counts[idx],
            "condition_idx": self.condition_idx[idx],
            "library_size": self.library_size[idx],
        }


class EncoderScvi(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_layers: int,
        dropout_rate: float,
        latent_dim: int,
    ) -> None:
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            in_dim = hidden_dim
        self.net = nn.Sequential(*layers)
        self.mean = nn.Linear(in_dim, latent_dim)
        self.logvar = nn.Linear(in_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mean(h), self.logvar(h)


class DecoderScvi(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        cond_dim: int,
        hidden_dim: int,
        n_layers: int,
        dropout_rate: float,
        output_dim: int,
    ) -> None:
        super().__init__()
        in_dim = latent_dim + cond_dim
        layers = []
        for _ in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, cond], dim=1))


class ConditionalScviVAE(nn.Module):
    def __init__(
        self,
        n_genes: int,
        n_latent: int,
        n_hidden: int,
        n_layers: int,
        dropout_rate: float,
        cond_dim: int,
        num_conditions: int,
        condition_dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = EncoderScvi(
            input_dim=n_genes,
            hidden_dim=n_hidden,
            n_layers=n_layers,
            dropout_rate=dropout_rate,
            latent_dim=n_latent,
        )
        self.decoder = DecoderScvi(
            latent_dim=n_latent,
            cond_dim=cond_dim,
            hidden_dim=n_hidden,
            n_layers=n_layers,
            dropout_rate=dropout_rate,
            output_dim=n_genes,
        )
        self.condition_embedding = nn.Embedding(num_conditions, cond_dim)
        self.condition_dropout = condition_dropout
        self.px_r = nn.Parameter(torch.zeros(n_genes))

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        counts: torch.Tensor,
        library_size: torch.Tensor,
        condition_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.log1p(counts)
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        cond_emb = self.condition_embedding(condition_idx)
        if self.training and self.condition_dropout > 0:
            keep_mask = torch.rand(cond_emb.size(0), device=cond_emb.device)
            keep_mask = keep_mask >= self.condition_dropout
            cond_emb = cond_emb * keep_mask.unsqueeze(1).float()
        dec_out = self.decoder(z, cond_emb)
        px_rate = torch.nn.functional.softplus(dec_out)
        px_mu = px_rate * library_size.unsqueeze(1)
        recon_loss = negative_binomial_nll(counts, px_mu, self.px_r)
        kl = 0.5 * torch.sum(
            torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=1
        )
        return recon_loss, kl, z

    def sample(
        self,
        condition_idx: torch.Tensor,
        library_size: torch.Tensor,
    ) -> torch.Tensor:
        z = torch.randn(condition_idx.size(0), self.encoder.mean.out_features, device=condition_idx.device)
        cond_emb = self.condition_embedding(condition_idx)
        dec_out = self.decoder(z, cond_emb)
        px_rate = torch.nn.functional.softplus(dec_out)
        px_mu = px_rate * library_size.unsqueeze(1)
        theta = torch.exp(self.px_r).unsqueeze(0).expand_as(px_mu)
        probs = theta / (theta + px_mu)
        nb_dist = torch.distributions.NegativeBinomial(total_count=theta, probs=probs)
        return nb_dist.sample()


def negative_binomial_nll(
    counts: torch.Tensor,
    mu: torch.Tensor,
    px_r: torch.Tensor,
) -> torch.Tensor:
    theta = torch.exp(px_r).unsqueeze(0)
    log_theta_mu = torch.log(theta + mu)
    res = (
        torch.lgamma(counts + theta)
        - torch.lgamma(theta)
        - torch.lgamma(counts + 1.0)
        + theta * (torch.log(theta) - log_theta_mu)
        + counts * (torch.log(mu + 1e-8) - log_theta_mu)
    )
    return -torch.sum(res, dim=1)


def _ensure_counts_layer(adata: ad.AnnData, counts_layer: str) -> None:
    if counts_layer in adata.layers:
        if "counts" not in adata.layers:
            adata.layers["counts"] = adata.layers[counts_layer].copy()
    elif "counts" not in adata.layers:
        adata.layers["counts"] = adata.X.copy()


def _build_condition_vocab(labels: np.ndarray) -> list[str]:
    return sorted({str(label) for label in labels})


def _split_conditions(
    labels: list[str],
    num_train: int,
    num_holdout: int,
    seed: int,
) -> HoldoutSplit:
    if num_train + num_holdout > len(labels):
        raise ValueError("Requested train+holdout classes exceed available classes.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(labels)
    holdout = list(perm[:num_holdout])
    train = list(perm[num_holdout : num_holdout + num_train])
    return HoldoutSplit(train_labels=train, holdout_labels=holdout)


class SCVIModel(BaseModel):
    """Custom conditional scVI model with condition embeddings."""

    def __init__(
        self,
        n_latent: int = 10,
        n_hidden: int = 128,
        n_layers: int = 1,
        dropout_rate: float = 0.1,
        n_top_genes: int = 4000,
        condition_embedding_dim: int = 16,
        condition_dropout: float = 0.0,
        num_train_classes: int = 200,
        num_holdout_classes: int = 10,
        holdout_seed: int = 42,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        kl_weight: float = 1.0,
        modality: str = "transcriptomics",
        **kwargs: Any,
    ) -> None:
        super().__init__(modality=modality)
        self.n_latent = n_latent
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.dropout_rate = dropout_rate
        self.n_top_genes = n_top_genes
        self.condition_embedding_dim = condition_embedding_dim
        self.condition_dropout = condition_dropout
        self.num_train_classes = num_train_classes
        self.num_holdout_classes = num_holdout_classes
        self.holdout_seed = holdout_seed
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.kl_weight = kl_weight
        self._extra_config = kwargs
        self.model: ConditionalScviVAE | None = None
        self._var_names: list[str] | None = None
        self._condition_labels: list[str] | None = None
        self._condition_to_index: dict[str, int] | None = None
        self._holdout_labels: list[str] | None = None
        self._mean_library_size: float | None = None

    def load_data(self, data_path: str | Path) -> ad.AnnData:
        return ad.read_h5ad(data_path)

    def preprocess(
        self,
        adata: ad.AnnData,
        n_top_genes: Optional[int] = None,
        counts_layer: str = "raw_counts",
    ) -> ad.AnnData:
        n_top_genes = n_top_genes or self.n_top_genes
        _ensure_counts_layer(adata, counts_layer)
        sc.pp.filter_genes(adata, min_counts=3)
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=n_top_genes,
            subset=True,
            layer="counts",
            flavor="seurat_v3",
        )
        return adata

    def _build_condition_index(self, labels: np.ndarray) -> np.ndarray:
        if self._condition_to_index is None:
            raise ValueError("Condition vocab not initialized.")
        return np.array([self._condition_to_index[str(label)] for label in labels])

    def _setup_model(self, n_genes: int, num_conditions: int) -> None:
        self.model = ConditionalScviVAE(
            n_genes=n_genes,
            n_latent=self.n_latent,
            n_hidden=self.n_hidden,
            n_layers=self.n_layers,
            dropout_rate=self.dropout_rate,
            cond_dim=self.condition_embedding_dim,
            num_conditions=num_conditions,
            condition_dropout=self.condition_dropout,
        )

    def fit(
        self,
        data_path: str | Path,
        output_dir: str | Path,
        perturbation_key: str = "Perturbation",
        context_key: str | list[str] | None = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        n_cells: Optional[int] = None,
        counts_layer: str = "raw_counts",
        max_epochs: int = 100,
        accelerator: str = "auto",
        devices: str = "auto",
        logger: Any | None = None,
        seed: int = 42,
        save_representations: bool = True,
    ) -> Dict[str, Any]:
        output_dir = Path(output_dir)
        representation_dir = output_dir / "representations"
        representation_dir.mkdir(parents=True, exist_ok=True)

        adata = self.load_data(data_path)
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
        labels = make_stratify_labels(
            adata, perturbation_key=perturbation_key, context_key=context_key
        )

        condition_vocab = _build_condition_vocab(labels)
        split = _split_conditions(
            condition_vocab,
            num_train=self.num_train_classes,
            num_holdout=self.num_holdout_classes,
            seed=self.holdout_seed,
        )
        self._condition_labels = condition_vocab
        self._condition_to_index = {
            label: idx for idx, label in enumerate(condition_vocab)
        }
        self._holdout_labels = split.holdout_labels

        train_mask = np.isin(labels, split.train_labels)
        adata_train = adata[train_mask].copy()
        adata_holdout = adata[~train_mask].copy()

        adata_train = stratified_train_val_test_split(
            adata_train,
            perturbation_key=perturbation_key,
            context_key=context_key,
            train_size=train_ratio,
            val_size=val_ratio,
            test_size=test_ratio,
            seed=seed,
        )

        adata_train = self.preprocess(adata_train, counts_layer=counts_layer)
        self._var_names = adata_train.var_names.tolist()

        _ensure_counts_layer(adata_train, counts_layer)
        counts = adata_train.layers["counts"]
        if hasattr(counts, "toarray"):
            counts = counts.toarray()
        else:
            counts = np.asarray(counts)
        labels_train = make_stratify_labels(
            adata_train, perturbation_key=perturbation_key, context_key=context_key
        )
        condition_idx = self._build_condition_index(labels_train)
        library_size = counts.sum(axis=1).astype(np.float32)
        self._mean_library_size = float(np.mean(library_size))

        dataset = CountsDataset(counts, condition_idx, library_size)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._setup_model(n_genes=counts.shape[1], num_conditions=len(condition_vocab))
        if self.model is None:
            raise ValueError("Failed to initialize model.")
        self.model.to(device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        self.model.train()
        for _ in range(max_epochs):
            for batch in loader:
                optimizer.zero_grad()
                batch_counts = batch["counts"].to(device)
                batch_cond = batch["condition_idx"].to(device)
                batch_lib = batch["library_size"].to(device)
                recon, kl, _ = self.model(batch_counts, batch_lib, batch_cond)
                loss = recon.mean() + self.kl_weight * kl.mean()
                loss.backward()
                optimizer.step()

        repr_path = None
        if save_representations:
            latent = self.infer(
                data_path=data_path,
                perturbation_key=perturbation_key,
                context_key=context_key,
                counts_layer=counts_layer,
                use_test_split=False,
            )
            adata_repr = ad.AnnData(X=latent, obs=adata_train.obs.copy())
            repr_path = representation_dir / "latent_representations.h5ad"
            adata_repr.write_h5ad(repr_path)

        holdout_metrics = {}
        if len(adata_holdout) > 0:
            holdout_metrics = self.evaluate_holdout(
                adata_holdout,
                perturbation_key=perturbation_key,
                context_key=context_key,
                counts_layer=counts_layer,
            )

        return {
            "final_epoch": max_epochs,
            "representation_path": str(repr_path) if repr_path is not None else None,
            "holdout_metrics": holdout_metrics,
            "holdout_labels": self._holdout_labels,
        }

    def infer(
        self,
        data_path: str | Path,
        perturbation_key: str = "Perturbation",
        context_key: str | list[str] | None = None,
        counts_layer: str = "raw_counts",
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        n_cells: Optional[int] = None,
        seed: int = 42,
        use_test_split: bool = False,
    ) -> np.ndarray:
        if self.model is None or self._var_names is None:
            raise ValueError("Model not trained. Call fit() first.")
        adata = self.load_data(data_path)

        if use_test_split:
            labels = make_stratify_labels(
                adata, perturbation_key=perturbation_key, context_key=context_key
            )
            adata = filter_min_samples(adata, labels, 10)
            adata = maybe_subsample(adata, n_cells, seed)
            labels = make_stratify_labels(
                adata, perturbation_key=perturbation_key, context_key=context_key
            )
            adata = filter_min_samples(adata, labels, 10)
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

        _ensure_counts_layer(adata, counts_layer)
        if not all(gene in adata.var_names for gene in self._var_names):
            missing = [gene for gene in self._var_names if gene not in adata.var_names]
            raise ValueError(
                "Inference data is missing genes from training HVG set. "
                f"Missing {len(missing)} genes."
            )
        adata = adata[:, self._var_names].copy()
        counts = adata.layers["counts"]
        if hasattr(counts, "toarray"):
            counts = counts.toarray()
        else:
            counts = np.asarray(counts)
        labels = make_stratify_labels(
            adata, perturbation_key=perturbation_key, context_key=context_key
        )
        condition_idx = self._build_condition_index(labels)
        library_size = counts.sum(axis=1).astype(np.float32)

        device = next(self.model.parameters()).device
        self.model.eval()
        with torch.no_grad():
            batch_counts = torch.from_numpy(counts).float().to(device)
            batch_cond = torch.from_numpy(condition_idx).long().to(device)
            batch_lib = torch.from_numpy(library_size).float().to(device)
            _, _, z = self.model(batch_counts, batch_lib, batch_cond)
        return z.cpu().numpy()

    def evaluate_holdout(
        self,
        adata: ad.AnnData,
        perturbation_key: str,
        context_key: str | list[str] | None,
        counts_layer: str,
    ) -> Dict[str, float]:
        if self.model is None:
            raise ValueError("Model not trained.")
        labels = make_stratify_labels(
            adata, perturbation_key=perturbation_key, context_key=context_key
        )
        mask = np.isin(labels, self._holdout_labels or [])
        if not np.any(mask):
            return {"holdout_nll": float("nan")}
        adata = adata[mask].copy()
        _ensure_counts_layer(adata, counts_layer)
        if not all(gene in adata.var_names for gene in self._var_names or []):
            missing = [gene for gene in (self._var_names or []) if gene not in adata.var_names]
            raise ValueError(
                "Holdout data is missing genes from training HVG set. "
                f"Missing {len(missing)} genes."
            )
        adata = adata[:, self._var_names].copy()
        counts = adata.layers["counts"]
        if hasattr(counts, "toarray"):
            counts = counts.toarray()
        else:
            counts = np.asarray(counts)
        condition_idx = self._build_condition_index(labels[mask])
        library_size = counts.sum(axis=1).astype(np.float32)

        device = next(self.model.parameters()).device
        self.model.eval()
        with torch.no_grad():
            batch_counts = torch.from_numpy(counts).float().to(device)
            batch_cond = torch.from_numpy(condition_idx).long().to(device)
            batch_lib = torch.from_numpy(library_size).float().to(device)
            recon, kl, _ = self.model(batch_counts, batch_lib, batch_cond)
        return {
            "holdout_nll": float(recon.mean().cpu().item()),
            "holdout_kl": float(kl.mean().cpu().item()),
        }

    def sample_conditions(
        self,
        condition_labels: list[str],
        n_samples_per_class: int = 10,
    ) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained.")
        if self._condition_to_index is None:
            raise ValueError("Condition vocab not initialized.")
        device = next(self.model.parameters()).device
        indices = []
        for label in condition_labels:
            if label not in self._condition_to_index:
                raise ValueError(f"Unknown condition label: {label}")
            indices.extend([self._condition_to_index[label]] * n_samples_per_class)
        condition_idx = torch.tensor(indices, device=device)
        library_size = torch.full(
            (len(indices),),
            float(self._mean_library_size or 1.0),
            device=device,
        )
        self.model.eval()
        with torch.no_grad():
            samples = self.model.sample(condition_idx, library_size)
        return samples.cpu().numpy()

    def generate_test(
        self,
        data_path: str | Path,
        output_dir: str | Path | None = None,
        perturbation_key: str = "Perturbation",
        context_key: str | list[str] | None = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        n_cells: Optional[int] = None,
        counts_layer: str = "raw_counts",
        seed: int = 42,
        n_samples_per_class: int = 10,
        timesteps: int | None = None,
        guidance_weight: float | None = None,
    ) -> ad.AnnData:
        """Generate samples conditioned on test-set perturbations."""
        if self.model is None or self._var_names is None:
            raise ValueError("Model not trained. Call fit() first.")
        del output_dir, counts_layer, timesteps, guidance_weight
        adata = self.load_data(data_path)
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
        adata_test = adata[adata.obs["split"] == "test"].copy()
        if perturbation_key not in adata_test.obs:
            raise KeyError(
                f"Missing perturbation_key '{perturbation_key}' in adata.obs"
            )
        test_labels = (
            adata_test.obs[perturbation_key].astype(str).unique().tolist()
        )
        if not test_labels:
            raise ValueError("No test labels available for generation.")
        samples = self.sample_conditions(
            test_labels, n_samples_per_class=n_samples_per_class
        )
        obs = {
            perturbation_key: np.repeat(test_labels, n_samples_per_class),
            "split": np.repeat("generated_test", len(samples)),
        }
        adata_gen = ad.AnnData(X=samples, obs=obs)
        adata_gen.var_names = self._var_names
        return adata_gen

    def forward(self, x: torch.Tensor, **kwargs: Any) -> Dict[str, torch.Tensor]:
        emb = self.get_representation(x, **kwargs)
        return {"output": emb, "embedding": emb}

    def get_representation(
        self, x: Optional[torch.Tensor] = None, **kwargs: Any
    ) -> torch.Tensor:
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        return torch.tensor(self.infer(**kwargs)).float()

    def compute_loss(
        self, batch: Dict[str, torch.Tensor], training: bool = True
    ) -> Dict[str, torch.Tensor]:
        device = batch["data"].device
        return {"loss": torch.tensor(0.0, device=device)}

    def save_checkpoint(self, dir_path: str | Path, overwrite: bool = True) -> None:
        if self.model is None:
            raise ValueError("No model to save. Call fit() first.")
        dir_path = Path(dir_path)
        if dir_path.exists() and not overwrite:
            raise FileExistsError(f"Checkpoint path exists: {dir_path}")
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.model.state_dict(),
            "var_names": self._var_names,
            "condition_labels": self._condition_labels,
            "model_config": {
                "n_latent": self.n_latent,
                "n_hidden": self.n_hidden,
                "n_layers": self.n_layers,
                "dropout_rate": self.dropout_rate,
                "condition_embedding_dim": self.condition_embedding_dim,
                "condition_dropout": self.condition_dropout,
            },
        }
        torch.save(payload, dir_path)

    def load_checkpoint(self, dir_path: str | Path, adata: ad.AnnData) -> None:
        dir_path = Path(dir_path)
        if not dir_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {dir_path}")
        payload = torch.load(dir_path, map_location="cpu")
        self._var_names = payload.get("var_names")
        self._condition_labels = payload.get("condition_labels")
        if self._condition_labels is None or self._var_names is None:
            raise ValueError("Checkpoint missing condition labels or var names.")
        self._condition_to_index = {
            label: idx for idx, label in enumerate(self._condition_labels)
        }
        self._setup_model(n_genes=len(self._var_names), num_conditions=len(self._condition_labels))
        if self.model is None:
            raise ValueError("Failed to initialize model.")
        self.model.load_state_dict(payload["state_dict"])
