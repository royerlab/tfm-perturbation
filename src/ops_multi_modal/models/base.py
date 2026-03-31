"""Base model interface for all models in the benchmark."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger(__name__)


class BaseModel(ABC, nn.Module):
    """Abstract base class for all models in the benchmark.

    All models (unimodal and multimodal) must implement this interface to ensure
    consistent behavior across the benchmarking framework.

    Parameters
    ----------
    modality : str
        Model modality type.
    """

    def __init__(self, modality: str = "unknown") -> None:
        super().__init__()
        self.modality = modality

    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs: Any) -> Dict[str, torch.Tensor]:
        """Forward pass through the model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor. Shape depends on modality:
            - Transcriptomics: (batch_size, n_genes)
            - Vision: (batch_size, channels, height, width)
        **kwargs : Any
            Additional model-specific arguments (e.g., gene_ids for foundation models).

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary with at least:
            - 'output': Model output (e.g., class logits, reconstructed input)
            - 'embedding': Learned representation for downstream evaluation
            - 'aux_losses': Optional auxiliary losses (e.g., reconstruction loss)
        """
        pass

    @abstractmethod
    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Extract learned representation for downstream evaluation.

        This method should return the embedding that will be used for
        evaluation tasks like linear probing or kNN classification.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        **kwargs : Any
            Additional model-specific arguments.

        Returns
        -------
        torch.Tensor
            Learned representation/embedding. Shape: (batch_size, embedding_dim)
        """
        pass

    @abstractmethod
    def compute_loss(
        self, batch: Dict[str, torch.Tensor], training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Compute loss for training/validation.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Batch of data containing at least 'data' and optionally 'labels',
            'metadata', etc.
        training : bool, default=True
            Whether in training mode (affects dropout, batch norm, etc.).

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary with 'loss' and optional auxiliary losses.
            - 'loss': Total loss (scalar)
            - Other keys: Auxiliary losses for logging
        """
        pass

    def get_modality(self) -> str:
        """Return modality type.

        Returns
        -------
        str
            One of: 'transcriptomics', 'vision', or 'multimodal'
        """
        return self.modality

    # -- shared metric logging helpers --------------------------------

    @staticmethod
    def _log_metrics(
        logger: Any | None,
        metrics: dict[str, float],
        step: int,
    ) -> None:
        """Log a dict of metrics to a Lightning-style logger."""
        if logger is None:
            return
        try:
            if hasattr(logger, "log_metrics"):
                logger.log_metrics(metrics=metrics, step=step)
                return
            experiment = getattr(logger, "experiment", None)
            if experiment is not None and hasattr(
                experiment, "log"
            ):
                payload = dict(metrics)
                payload["step"] = step
                experiment.log(payload)
        except Exception as exc:
            log.warning(
                "Metric logging failed at step %s: %s",
                step,
                exc,
            )

    @staticmethod
    def _sanitize_metric_key(key: str) -> str:
        """Sanitize metric names for logger backends."""
        return (
            str(key).replace("/", "_").replace(" ", "_")
        )

    def _build_metric_log_payload(
        self, prefix: str, metrics: dict[str, Any]
    ) -> dict[str, float]:
        """Build ``prefix/key -> float`` dict for logging."""
        payload: dict[str, float] = {}
        for key, value in metrics.items():
            if not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                continue
            metric_key = self._sanitize_metric_key(key)
            payload[f"{prefix}/{metric_key}"] = float(value)
        return payload

    # -- parameter counting ------------------------------------------

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Count number of model parameters.

        Parameters
        ----------
        trainable_only : bool, default=True
            If True, count only trainable parameters.

        Returns
        -------
        int
            Number of parameters.
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
