"""scVI model wrapper for gene expression data."""

from pathlib import Path
from typing import Any, Dict, Optional

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import scanpy as sc  # type: ignore[import-untyped]
import torch
from scvi.model import SCVI  # type: ignore[import-untyped]

from ops_multi_modal.models.base import BaseModel
from ops_multi_modal.utils import make_stratify_labels, stratified_train_val_test_split


class SCVIModel(BaseModel):
    """scVI model for gene expression embedding.

    Wraps scvi-tools SCVI to conform to benchmarking interface.

    Parameters
    ----------
    n_latent : int
        Latent space dimensionality.
    n_hidden : int
        Hidden layer size.
    n_layers : int
        Number of hidden layers.
    dropout_rate : float
        Dropout rate.
    n_top_genes : int
        Number of highly variable genes to select.
    batch_key : str | None
        Column in adata.obs for batch correction.
    modality : str
        Modality type.
    """

    def __init__(
        self,
        n_latent: int = 10,
        n_hidden: int = 128,
        n_layers: int = 1,
        dropout_rate: float = 0.1,
        n_top_genes: int = 4000,
        batch_key: Optional[str] = None,
        modality: str = "transcriptomics",
        **kwargs: Any,
    ) -> None:
        """Initialize scVI model."""
        super().__init__(modality=modality)

        self.n_latent = n_latent
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.dropout_rate = dropout_rate
        self.n_top_genes = n_top_genes
        self.batch_key = batch_key
        self.model: SCVI | None = None
        self.adata: ad.AnnData | None = None
        # Store extra kwargs (e.g., max_epochs, accelerator, devices) for later use
        self._extra_config = kwargs

    def load_data(self, data_path: str | Path) -> ad.AnnData:
        """Load AnnData from file.

        Parameters
        ----------
        data_path : str | Path
            Path to .h5ad file.

        Returns
        -------
        ad.AnnData
            Loaded annotated data matrix.
        """
        return ad.read_h5ad(data_path)

    def preprocess(
        self,
        adata: ad.AnnData,
        n_top_genes: Optional[int] = None,
        counts_layer: str = "raw_counts",
    ) -> ad.AnnData:
        """Preprocess data with highly variable gene selection.

        Parameters
        ----------
        adata : ad.AnnData
            Input annotated data matrix.
        n_top_genes : int, optional
            Number of top highly variable genes to select.
            If None, uses self.n_top_genes.
        counts_layer : str, default="raw_counts"
            Name of layer containing raw counts. If not present,
            will use adata.X and store a copy in "counts" layer.

        Returns
        -------
        ad.AnnData
            Preprocessed data with HVG selection.
        """
        n_top_genes = n_top_genes or self.n_top_genes

        # Ensure we have counts in a layer for scVI
        if counts_layer in adata.layers:
            # Use existing counts layer
            if "counts" not in adata.layers:
                adata.layers["counts"] = adata.layers[counts_layer].copy()
        elif "counts" not in adata.layers:
            # Store X as counts (assume X has raw counts)
            adata.layers["counts"] = adata.X.copy()

        # Filter genes with minimum counts
        sc.pp.filter_genes(adata, min_counts=3)

        # Select highly variable genes using counts layer
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=n_top_genes,
            subset=True,
            layer="counts",
            flavor="seurat_v3",
        )

        return adata

    def setup(self, adata: ad.AnnData, counts_layer: str = "counts") -> None:
        """Setup model with AnnData.

        Parameters
        ----------
        adata : ad.AnnData
            Annotated data matrix (should be preprocessed).
        counts_layer : str, default="counts"
            Name of layer containing raw counts for scVI.
        """
        self.adata = adata
        SCVI.setup_anndata(adata, layer=counts_layer, batch_key=self.batch_key)
        self.model = SCVI(
            adata,
            n_latent=self.n_latent,
            n_hidden=self.n_hidden,
            n_layers=self.n_layers,
            dropout_rate=self.dropout_rate,
        )

    def train_scvi(self, max_epochs: int = 400, **kwargs: Any) -> None:
        """Train scVI model.

        Parameters
        ----------
        max_epochs : int
            Training epochs.
        **kwargs : Any
            Additional training arguments.
        """
        if self.model is None:
            raise ValueError("Call setup() first")
        self.model.train(max_epochs=max_epochs, **kwargs)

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
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Fit scVI model and save latent representations.

        Performs stratified train/val/test split, trains on train subset only,
        and saves latent representations for all cells.

        Parameters
        ----------
        data_path : str | Path
            Path to .h5ad file.
        output_dir : str | Path
            Output directory for representations.
        perturbation_key : str
            Column in adata.obs for perturbations.
        context_key : str | list[str] | None
            Column(s) in adata.obs used as context for stratification.
        train_ratio : float
            Fraction of data for training.
        val_ratio : float
            Fraction of data for validation.
        test_ratio : float
            Fraction of data for testing.
        n_cells : int, optional
            Subsample to this many cells (for testing).
        counts_layer : str
            Name of layer containing raw counts.
        max_epochs : int
            Maximum training epochs.
        accelerator : str
            Accelerator type for PyTorch Lightning.
        devices : str
            Device specification for PyTorch Lightning.
        seed : int
            Random seed.

        Returns
        -------
        Dict[str, Any]
            Training results with history and representation path.
        """
        output_dir = Path(output_dir)
        representation_dir = output_dir / "representations"
        representation_dir.mkdir(parents=True, exist_ok=True)

        # Load data
        adata = self.load_data(data_path)

        # Filter out classes with fewer than 10 samples (required for stratified split
        # with 80/10/10 ratio - need enough samples to have at least 1 in val and test)
        min_samples = 10
        labels = make_stratify_labels(
            adata, perturbation_key=perturbation_key, context_key=context_key
        )
        unique_labels, label_counts = np.unique(labels, return_counts=True)
        valid_labels = unique_labels[label_counts >= min_samples]
        n_removed = len(adata) - np.isin(labels, valid_labels).sum()
        if n_removed > 0:
            adata = adata[np.isin(labels, valid_labels)].copy()

        # Subset data if n_cells is specified (for testing)
        if n_cells is not None and n_cells < len(adata):
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(adata), size=n_cells, replace=False)
            adata = adata[idx].copy()

            # Re-filter after subsampling
            labels = make_stratify_labels(
                adata, perturbation_key=perturbation_key, context_key=context_key
            )
            unique_labels, label_counts = np.unique(labels, return_counts=True)
            valid_labels = unique_labels[label_counts >= min_samples]
            adata = adata[np.isin(labels, valid_labels)].copy()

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

        # Preprocess full data (HVG selection)
        adata = self.preprocess(adata, counts_layer=counts_layer)

        # Subset to train cells
        train_mask = adata.obs["split"] == "train"
        adata_train = adata[train_mask].copy()

        # Setup and train on train subset only
        self.setup(adata_train)
        self.train_scvi(
            max_epochs=max_epochs,
            accelerator=accelerator,
            devices=devices,
        )

        # Extract representations for ALL cells
        if self.model is None:
            raise ValueError("Model was not initialized during training")
        latent = self.model.get_latent_representation(adata)

        # Create output AnnData with latent representations
        adata_repr = ad.AnnData(
            X=latent,
            obs=adata.obs.copy(),
        )

        # Save representations
        repr_path = representation_dir / "latent_representations.h5ad"
        adata_repr.write_h5ad(repr_path)

        # Return training history from scVI
        history = {}
        if self.model is not None and hasattr(self.model, "history"):
            history = dict(self.model.history)

        return {
            "history": history,
            "final_epoch": max_epochs,
            "representation_path": str(repr_path),
        }

    def forward(self, x: torch.Tensor, **kwargs: Any) -> Dict[str, torch.Tensor]:
        """Forward pass (delegates to get_representation).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor (batch_size, n_genes).
        **kwargs : Any
            Additional arguments.

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary with 'output' and 'embedding'.
        """
        emb = self.get_representation(x, **kwargs)
        return {"output": emb, "embedding": emb}

    def get_representation(
        self, x: Optional[torch.Tensor] = None, **kwargs: Any
    ) -> torch.Tensor:
        """Extract scVI latent representation.

        Parameters
        ----------
        x : torch.Tensor, optional
            Not used for scVI (kept for interface compatibility).
        **kwargs : Any
            Additional arguments passed to get_latent_representation.

        Returns
        -------
        torch.Tensor
            Latent embedding of shape (n_cells, n_latent).
        """
        if self.model is None:
            raise ValueError("Model not trained. Call setup() and train_scvi() first.")

        latent = self.model.get_latent_representation(**kwargs)
        return torch.from_numpy(latent).float()

    def compute_loss(
        self, batch: Dict[str, torch.Tensor], training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Compute loss (handled internally by scVI).

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Batch data.
        training : bool
            Training mode flag.

        Returns
        -------
        Dict[str, torch.Tensor]
            Loss dictionary.
        """
        device = batch["data"].device
        return {"loss": torch.tensor(0.0, device=device)}

    def save_checkpoint(self, dir_path: str | Path, overwrite: bool = True) -> None:
        """Save model checkpoint using scVI's native format.

        Parameters
        ----------
        dir_path : str | Path
            Directory path to save the model.
        overwrite : bool, default=True
            Whether to overwrite existing checkpoint.
        """
        if self.model is None:
            raise ValueError("No model to save. Call setup() and train_scvi() first.")

        dir_path = Path(dir_path)
        dir_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(dir_path), overwrite=overwrite)

    def load_checkpoint(self, dir_path: str | Path, adata: ad.AnnData) -> None:
        """Load model checkpoint.

        Parameters
        ----------
        dir_path : str | Path
            Directory path containing saved model.
        adata : ad.AnnData
            AnnData object (must have same structure as training data).
        """
        self.adata = adata
        self.model = SCVI.load(str(dir_path), adata=adata)
