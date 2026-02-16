"""Lightning DataModule for perturbation-aligned Cellxstate RNA+imaging training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict, Union

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import pytorch_lightning as pl
import scipy.sparse as sp  # type: ignore[import-untyped]
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class _RnaView:
    rna_rows: np.ndarray
    batch_codes: np.ndarray
    perturbations: np.ndarray


class _Sample(TypedDict):
    counts: torch.Tensor
    genes: torch.Tensor
    library_size: torch.Tensor
    batch: torch.Tensor
    perturbation: str
    perturbation_encoded: torch.Tensor
    imaging: torch.Tensor
    genes_subset: torch.Tensor
    counts_subset: torch.Tensor


class CellxstatePairedDataset(Dataset):
    def __init__(
        self,
        adata_rna: ad.AnnData,
        adata_imaging: ad.AnnData,
        rna_view: _RnaView,
        perturbation_to_imaging_rows: Dict[str, np.ndarray],
        gene_tokens: np.ndarray,
        perturbation_to_index: Dict[str, int],
        n_images: int,
        sample_genes: str = "none",
        genes_seq_len: int | None = None,
        mask_token_idx: int = 0,
        seed: int = 0,
    ) -> None:
        self.adata_rna = adata_rna
        self.adata_imaging = adata_imaging
        self.rna_rows = rna_view.rna_rows
        self.batch_codes = rna_view.batch_codes
        self.perturbations = rna_view.perturbations
        self.perturbation_to_imaging_rows = perturbation_to_imaging_rows
        self.gene_tokens = gene_tokens.astype(np.int64, copy=False)
        self.perturbation_to_index = perturbation_to_index
        self.n_images = n_images
        self.sample_genes = sample_genes
        self.genes_seq_len = genes_seq_len if genes_seq_len is not None else len(self.gene_tokens)
        self.mask_token_idx = mask_token_idx
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rna_rows)

    def _sample_imaging_rows(self, perturbation: str, idx: int) -> np.ndarray:
        candidates = self.perturbation_to_imaging_rows[perturbation]
        rng = np.random.default_rng(self.seed + idx)
        if len(candidates) >= self.n_images:
            sampled = rng.choice(candidates, size=self.n_images, replace=False)
            return sampled.astype(np.int64, copy=False)

        base = rng.permutation(candidates)
        n_missing = self.n_images - len(base)
        pad = rng.choice(candidates, size=n_missing, replace=True)
        sampled = np.concatenate([base, pad])
        return sampled.astype(np.int64, copy=False)

    @staticmethod
    def _to_1d_float_tensor(row: Union[np.ndarray, sp.spmatrix]) -> torch.Tensor:
        row_array = row.toarray() if sp.issparse(row) else np.asarray(row)
        array = np.asarray(row_array).reshape(-1).astype(np.float32, copy=False)
        return torch.from_numpy(array)

    @staticmethod
    def _to_2d_float_tensor(rows: Union[np.ndarray, sp.spmatrix]) -> torch.Tensor:
        rows_array = rows.toarray() if sp.issparse(rows) else np.asarray(rows)
        array = np.asarray(rows_array).astype(np.float32, copy=False)
        return torch.from_numpy(array)

    def _tokenize_row(self, counts: np.ndarray) -> dict[str, torch.Tensor]:
        gene_idx = self.gene_tokens
        library_size = counts.sum(keepdims=True, dtype=np.float32)
        result = {
            "genes": torch.from_numpy(gene_idx.copy()),
            "library_size": torch.from_numpy(library_size.astype(np.float32, copy=False)),
        }
        if self.sample_genes == "none":
            return result

        expressed = counts > 0
        genes_subset = np.full(self.genes_seq_len, self.mask_token_idx, dtype=np.int64)
        counts_subset = np.zeros(self.genes_seq_len, dtype=np.float32)
        expressed_idx = np.flatnonzero(expressed)[: self.genes_seq_len]
        n_expressed = len(expressed_idx)
        genes_subset[:n_expressed] = gene_idx[expressed_idx]
        counts_subset[:n_expressed] = counts[expressed_idx]
        result["genes_subset"] = torch.from_numpy(genes_subset)
        result["counts_subset"] = torch.from_numpy(counts_subset)
        return result

    def __getitem__(self, idx: int) -> _Sample:
        rna_row = int(self.rna_rows[idx])
        perturbation = str(self.perturbations[idx])
        batch_code = int(self.batch_codes[idx])
        counts = self._to_1d_float_tensor(self.adata_rna.X[rna_row])
        imaging_rows = self._sample_imaging_rows(perturbation, idx)
        imaging = self._to_2d_float_tensor(self.adata_imaging.X[imaging_rows])
        tokenized = self._tokenize_row(counts.numpy())
        return {
            "counts": counts,
            "genes": tokenized["genes"],
            "library_size": tokenized["library_size"],
            "batch": torch.tensor(batch_code, dtype=torch.long),
            "perturbation": perturbation,
            "perturbation_encoded": torch.tensor(
                self.perturbation_to_index[perturbation], dtype=torch.long
            ),
            "imaging": imaging,
            "genes_subset": tokenized.get("genes_subset", torch.empty(0, dtype=torch.long)),
            "counts_subset": tokenized.get("counts_subset", torch.empty(0, dtype=torch.float32)),
        }


class CellxstateLightningDataModule(pl.LightningDataModule):
    def __init__(
        self,
        rna_zarr_path: str,
        imaging_zarr_path: str,
        split_dir: str,
        split_id: int = 0,
        n_images: int = 3,
        batch_size: int = 128,
        num_workers: int = 0,
        sample_genes: str = "none",
        genes_seq_len: int | None = None,
        seed: int = 0,
        drop_last: bool = False,
        pin_memory: bool = False,
        rna_batch_col: str = "Batch",
        perturbation_col: str = "perturbation",
        perturbation_label_key: str = "perturbation_label",
    ) -> None:
        super().__init__()
        self.rna_zarr_path = rna_zarr_path
        self.imaging_zarr_path = imaging_zarr_path
        self.split_dir = split_dir
        self.split_id = split_id
        self.n_images = n_images
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.sample_genes = sample_genes
        self.genes_seq_len = genes_seq_len
        self.seed = seed
        self.drop_last = drop_last
        self.pin_memory = pin_memory
        self.rna_batch_col = rna_batch_col
        self.perturbation_col = perturbation_col
        self.perturbation_label_key = perturbation_label_key

        self.adata_rna: Optional[ad.AnnData] = None
        self.adata_imaging: Optional[ad.AnnData] = None
        self.train_dataset: Optional[CellxstatePairedDataset] = None
        self.val_dataset: Optional[CellxstatePairedDataset] = None
        self.test_dataset: Optional[CellxstatePairedDataset] = None
        self.batch_to_index: Dict[str, int] = {}
        self.vocabulary_encoder: Any | None = None
        self._gene_tokens: np.ndarray | None = None
        self._perturbation_to_index: Dict[str, int] = {}
        self._mask_token_idx: int = 0

    def set_vocabulary_encoder(self, vocabulary_encoder: Any) -> None:
        self.vocabulary_encoder = vocabulary_encoder
        self._mask_token_idx = int(getattr(vocabulary_encoder, "mask_token_idx", 0))
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def _split_path(self) -> Path:
        return Path(self.split_dir) / f"seed_{self.split_id}.json"

    def _load_explicit_perturbation_splits(self) -> dict[str, set[str]]:
        payload = json.loads(self._split_path().read_text(encoding="utf-8"))
        return {
            "train": {str(v) for v in payload["train"]},
            "val": {str(v) for v in payload["val"]},
            "test": {str(v) for v in payload["test"]},
        }

    def _build_perturbation_index(self) -> Dict[str, np.ndarray]:
        assert self.adata_imaging is not None
        perturbations = self.adata_imaging.obs[self.perturbation_col].astype(str).to_numpy()
        mapping: Dict[str, List[int]] = {}
        for i, perturbation in enumerate(perturbations):
            mapping.setdefault(perturbation, []).append(i)
        return {key: np.asarray(rows, dtype=np.int64) for key, rows in mapping.items()}

    def _build_rna_view(self) -> _RnaView:
        assert self.adata_rna is not None
        obs = self.adata_rna.obs
        perturbations = obs[self.perturbation_col].astype(str).to_numpy()
        batch_labels = obs[self.rna_batch_col].astype(str).to_numpy()
        rna_rows = np.arange(self.adata_rna.n_obs, dtype=np.int64)
        unique_batches = sorted(np.unique(batch_labels))
        self.batch_to_index = {label: i for i, label in enumerate(unique_batches)}
        batch_codes = np.asarray([self.batch_to_index[label] for label in batch_labels], dtype=np.int64)
        return _RnaView(rna_rows=rna_rows, batch_codes=batch_codes, perturbations=perturbations)

    @staticmethod
    def _validate_matching_perturbations(
        rna_perturbations: np.ndarray, imaging_perturbation_keys: np.ndarray
    ) -> None:
        if set(rna_perturbations.tolist()) != set(imaging_perturbation_keys.tolist()):
            raise ValueError("RNA and imaging perturbation sets must match exactly.")

    def _build_tokenization_state(self, rna_view: _RnaView) -> None:
        assert self.adata_rna is not None
        var_names = self.adata_rna.var_names.to_numpy().astype(str)
        if self.vocabulary_encoder is not None:
            self._gene_tokens = self.vocabulary_encoder.encode_genes(var_names)
            self._mask_token_idx = int(getattr(self.vocabulary_encoder, "mask_token_idx", 0))
            classes2idx = getattr(self.vocabulary_encoder, "classes2idx", {})
            if self.perturbation_label_key in classes2idx:
                self._perturbation_to_index = dict(classes2idx[self.perturbation_label_key])
            else:
                unique_perts = sorted(np.unique(rna_view.perturbations).tolist())
                self._perturbation_to_index = {p: i for i, p in enumerate(unique_perts)}
        else:
            self._gene_tokens = np.arange(1, len(var_names) + 1, dtype=np.int64)
            unique_perts = sorted(np.unique(rna_view.perturbations).tolist())
            self._perturbation_to_index = {p: i for i, p in enumerate(unique_perts)}
            if self.genes_seq_len is None:
                self.genes_seq_len = len(self._gene_tokens)
        if self.genes_seq_len is None:
            self.genes_seq_len = len(self._gene_tokens)

    @staticmethod
    def _slice_rna_view(rna_view: _RnaView, idx: np.ndarray) -> _RnaView:
        return _RnaView(
            rna_rows=rna_view.rna_rows[idx],
            batch_codes=rna_view.batch_codes[idx],
            perturbations=rna_view.perturbations[idx],
        )

    @staticmethod
    def _collate_fn(
        batch: List[_Sample], perturbation_label_key: str
    ) -> Dict[str, Union[torch.Tensor, List[str]]]:
        collated: Dict[str, Union[torch.Tensor, List[str]]] = {
            "counts": torch.stack([item["counts"] for item in batch]),
            "genes": torch.stack([item["genes"] for item in batch]),
            "library_size": torch.stack([item["library_size"] for item in batch]),
            "batch": torch.stack([item["batch"] for item in batch]),
            "perturbation": [str(item["perturbation"]) for item in batch],
            "imaging": torch.stack([item["imaging"] for item in batch]),
        }
        if perturbation_label_key == "perturbation":
            collated["perturbation_raw"] = list(collated["perturbation"])
        collated[perturbation_label_key] = torch.stack(
            [item["perturbation_encoded"] for item in batch]
        )
        has_subset = any(item["genes_subset"].numel() > 0 for item in batch)
        if has_subset:
            collated["genes_subset"] = torch.stack([item["genes_subset"] for item in batch])
            collated["counts_subset"] = torch.stack([item["counts_subset"] for item in batch])
        return collated

    def setup(self, stage: Optional[str] = None) -> None:
        del stage
        if self.train_dataset is not None and self.val_dataset is not None and self.test_dataset is not None:
            return

        self.adata_rna = ad.read_zarr(self.rna_zarr_path)
        self.adata_imaging = ad.read_zarr(self.imaging_zarr_path)
        perturbation_to_imaging_rows = self._build_perturbation_index()
        rna_view = self._build_rna_view()
        self._build_tokenization_state(rna_view)
        self._validate_matching_perturbations(
            rna_perturbations=np.unique(rna_view.perturbations),
            imaging_perturbation_keys=np.array(list(perturbation_to_imaging_rows.keys())),
        )

        explicit = self._load_explicit_perturbation_splits()
        train_mask = np.isin(rna_view.perturbations, np.array(list(explicit["train"])))
        val_mask = np.isin(rna_view.perturbations, np.array(list(explicit["val"])))
        test_mask = np.isin(rna_view.perturbations, np.array(list(explicit["test"])))
        train_rows = np.sort(rna_view.rna_rows[train_mask])
        val_rows = np.sort(rna_view.rna_rows[val_mask])
        test_rows = np.sort(rna_view.rna_rows[test_mask])

        train_idx = np.searchsorted(rna_view.rna_rows, train_rows)
        val_idx = np.searchsorted(rna_view.rna_rows, val_rows)
        test_idx = np.searchsorted(rna_view.rna_rows, test_rows)

        common = {
            "adata_rna": self.adata_rna,
            "adata_imaging": self.adata_imaging,
            "perturbation_to_imaging_rows": perturbation_to_imaging_rows,
            "gene_tokens": self._gene_tokens if self._gene_tokens is not None else np.array([], dtype=np.int64),
            "perturbation_to_index": self._perturbation_to_index,
            "n_images": self.n_images,
            "sample_genes": self.sample_genes,
            "genes_seq_len": self.genes_seq_len,
            "mask_token_idx": self._mask_token_idx,
        }
        self.train_dataset = CellxstatePairedDataset(
            rna_view=self._slice_rna_view(rna_view, train_idx),
            seed=self.seed,
            **common,
        )
        self.val_dataset = CellxstatePairedDataset(
            rna_view=self._slice_rna_view(rna_view, val_idx),
            seed=self.seed + 10_000,
            **common,
        )
        self.test_dataset = CellxstatePairedDataset(
            rna_view=self._slice_rna_view(rna_view, test_idx),
            seed=self.seed + 20_000,
            **common,
        )

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("Call setup() before requesting train_dataloader().")
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
            collate_fn=lambda b: self._collate_fn(b, self.perturbation_label_key),
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("Validation dataset is not available.")
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
            collate_fn=lambda b: self._collate_fn(b, self.perturbation_label_key),
        )

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise RuntimeError("Test dataset is not available.")
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
            collate_fn=lambda b: self._collate_fn(b, self.perturbation_label_key),
        )
