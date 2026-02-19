"""Preprocessing utilities for OPS multi-modal workflows."""

from .gene_emb import (  # type: ignore[import-untyped]
    get_scldm_gene_embedding,
)

__all__ = ["get_scldm_gene_embedding"]
