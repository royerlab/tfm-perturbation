"""PCA model implementation (simple baseline)."""

from typing import Any, Dict

import numpy as np
import torch
from sklearn.decomposition import PCA  # type: ignore[import-untyped]

from tfm_perturbation.models.base import BaseModel


class PCAModel(BaseModel):
    """PCA-based model for transcriptomics data.

    This is a simple baseline that uses scikit-learn's PCA for dimensionality
    reduction. It serves as a non-trainable baseline for comparison.

    Parameters
    ----------
    n_components : int
        Number of PCA components.
    whiten : bool
        Whether to whiten the data.
    random_state : int
        Random seed.
    modality : str
        Modality type.
    """

    def __init__(
        self,
        n_components: int = 50,
        whiten: bool = False,
        random_state: int = 42,
        modality: str = "transcriptomics",
    ) -> None:
        super().__init__(modality=modality)

        self.n_components = n_components
        self.whiten = whiten
        self.random_state = random_state

        # Initialize sklearn PCA
        self.pca = PCA(
            n_components=self.n_components,
            whiten=self.whiten,
            random_state=self.random_state,
        )

        self.is_fitted = False

    def forward(self, x: torch.Tensor, **kwargs: Any) -> Dict[str, torch.Tensor]:
        """Forward pass through PCA.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor. Shape: (batch_size, n_genes)
        **kwargs : Any
            Additional arguments (unused for PCA).

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary with 'output' and 'embedding' (same for PCA).
        """
        # Convert to numpy, apply PCA, convert back to torch
        x_np = x.detach().cpu().numpy()

        if not self.is_fitted:
            raise ValueError(
                "PCA model is not fitted. Call `fit(data)` before `forward`/`get_representation`."
            )

        embedding_np = self.pca.transform(x_np)
        embedding = torch.from_numpy(embedding_np).to(x.device).float()

        return {
            "output": embedding,  # PCA output is the embedding
            "embedding": embedding,
        }

    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Extract PCA representation.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        **kwargs : Any
            Additional arguments.

        Returns
        -------
        torch.Tensor
            PCA embedding.
        """
        return self.forward(x, **kwargs)["embedding"]

    def compute_loss(
        self, batch: Dict[str, torch.Tensor], training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Compute loss (identity for PCA since it's non-trainable).

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Batch containing 'data' and optionally 'labels'.
        training : bool, default=True
            Training mode flag (unused for PCA).

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary with zero loss.
        """
        # PCA doesn't have a trainable loss, return zero
        device = batch["data"].device
        return {"loss": torch.tensor(0.0, device=device)}

    def fit(self, data: np.ndarray) -> None:
        """Fit PCA on training data.

        Parameters
        ----------
        data : np.ndarray
            Training data. Shape: (n_samples, n_genes)
        """
        self.pca.fit(data)
        self.is_fitted = True

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Return number of parameters (0 for PCA).

        Parameters
        ----------
        trainable_only : bool, default=True
            Ignored for PCA.

        Returns
        -------
        int
            Always returns 0 since PCA has no trainable parameters.
        """
        return 0
