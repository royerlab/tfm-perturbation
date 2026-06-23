"""Linear model implementation (trainable baseline)."""

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tfm_perturbation.models.base import BaseModel


class LinearModel(BaseModel):
    """Linear model for transcriptomics data.

    Simple baseline with optional hidden layers (becomes MLP if hidden_dims
    is not empty). Demonstrates a trainable baseline for supervised learning.

    Parameters
    ----------
    input_dim : int
        Input dimension (number of genes).
    embedding_dim : int
        Output embedding dimension.
    hidden_dims : List[int]
        List of hidden layer dimensions (empty for purely linear).
    num_classes : int | None
        Number of classes for classification.
    activation : str
        Activation function ('relu', 'gelu', 'tanh').
    dropout : float
        Dropout rate.
    use_batch_norm : bool
        Whether to use batch normalization.
    modality : str
        Modality type.
    """

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int = 64,
        hidden_dims: Optional[List[int]] = None,
        num_classes: Optional[int] = None,
        activation: str = "relu",
        dropout: float = 0.1,
        use_batch_norm: bool = True,
        modality: str = "transcriptomics",
    ) -> None:
        super().__init__(modality=modality)

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims or []
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.dropout_rate = dropout
        self.use_batch_norm = use_batch_norm

        # Activation function
        self.activation = self._get_activation(activation.lower())

        # Build network
        layers: List[nn.Module] = []
        prev_dim = self.input_dim

        # Hidden layers
        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if self.use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(self.activation)
            layers.append(nn.Dropout(self.dropout_rate))
            prev_dim = hidden_dim

        # Embedding layer
        layers.append(nn.Linear(prev_dim, self.embedding_dim))

        self.encoder = nn.Sequential(*layers)

        # Task head (for classification)
        self.classifier: Optional[nn.Linear] = None
        if self.num_classes is not None:
            self.classifier = nn.Linear(self.embedding_dim, self.num_classes)

    def _get_activation(self, name: str) -> nn.Module:
        """Get activation function by name.

        Parameters
        ----------
        name : str
            Activation name.

        Returns
        -------
        nn.Module
            Activation module.
        """
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
            "leaky_relu": nn.LeakyReLU(),
        }
        return activations.get(name, nn.ReLU())

    def forward(self, x: torch.Tensor, **kwargs: Any) -> Dict[str, torch.Tensor]:
        """Forward pass through the model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor. Shape: (batch_size, input_dim)
        **kwargs : Any
            Additional arguments (unused).

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary with 'output', 'embedding', and optionally 'logits'.
        """
        # Get embedding
        embedding = self.encoder(x)

        # Get class logits if classifier exists
        output = {}
        output["embedding"] = embedding

        if self.classifier is not None:
            logits = self.classifier(embedding)
            output["output"] = logits
            output["logits"] = logits
        else:
            output["output"] = embedding

        return output

    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Extract learned representation.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        **kwargs : Any
            Additional arguments.

        Returns
        -------
        torch.Tensor
            Learned embedding. Shape: (batch_size, embedding_dim)
        """
        result: torch.Tensor = self.encoder(x)
        return result

    def compute_loss(
        self, batch: Dict[str, torch.Tensor], training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Compute loss for training/validation.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Batch containing 'data' and 'label'.
        training : bool, default=True
            Training mode flag.

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary with 'loss'.

        Raises
        ------
        ValueError
            If classifier is not defined or labels are missing.
        """
        if self.classifier is None:
            raise ValueError("Classifier not defined. Cannot compute supervised loss.")

        if "label" not in batch:
            raise ValueError("Labels missing from batch.")

        # Set mode
        self.train(training)

        # Forward pass
        x = batch["data"]
        labels = batch["label"]

        output = self.forward(x)
        logits = output["logits"]

        # Compute cross-entropy loss
        loss = F.cross_entropy(logits, labels)

        return {"loss": loss}
