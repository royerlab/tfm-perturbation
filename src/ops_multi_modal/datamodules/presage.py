"""Datamodule for PRESAGE runs on preprocessed AnnData + explicit split JSON."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import pytorch_lightning as pl

from ops_multi_modal.utils import load_split_json, normalize_perturbation_label


class PresageAnnDataDataModule(pl.LightningDataModule):
    """Minimal datamodule exposing fields required by PRESAGEModel.fit()."""

    def __init__(
        self,
        dataset: str,
        data_file_path: str,
        split_json_path: str,
        split_id: int = 0,
        perturbation_col: str = "perturbation",
        control_label: str = "control",
        batch_size: int = 128,
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.data_file_path = data_file_path
        self.split_json_path = split_json_path
        self.split_id = int(split_id)
        self.perturbation_col = perturbation_col
        self.control_label = control_label
        self.batch_size = int(batch_size)
        self.adata_rna: Optional[ad.AnnData] = None

    def _load_split_payload(self) -> dict[str, list[str]]:
        return load_split_json(self.split_json_path, split_id=self.split_id)

    def _resolve_perturbation_column(self, adata: ad.AnnData) -> str:
        if self.perturbation_col in adata.obs:
            return self.perturbation_col
        normalized = {
            str(col).replace("_", "").replace("-", "").lower(): str(col)
            for col in adata.obs.columns
        }
        candidates = [
            self.perturbation_col,
            str(self.perturbation_col).lower(),
            str(self.perturbation_col).title(),
            "perturbation",
            "Perturbation",
        ]
        for candidate in candidates:
            key = candidate.replace("_", "").replace("-", "").lower()
            if key in normalized:
                return normalized[key]
        raise KeyError(
            f"Perturbation column '{self.perturbation_col}' missing in {self.data_file_path}"
        )

    def setup(self, stage: Optional[str] = None) -> None:
        del stage
        if self.adata_rna is not None:
            return

        data_path = Path(self.data_file_path)
        if not data_path.exists():
            raise FileNotFoundError(f"AnnData file not found: {data_path}")
        print(f"Loading data from {data_path}")
        if data_path.is_dir() or data_path.suffix == ".zarr":
            adata = ad.read_zarr(str(data_path))
        else:
            adata = ad.read_h5ad(data_path)
        self.perturbation_col = self._resolve_perturbation_column(adata)
        if "gene_name" not in adata.var.columns:
            adata.var["gene_name"] = adata.var_names.astype(str)
        adata.var_names_make_unique()

        observed = set(
            adata.obs[self.perturbation_col]
            .astype(str)
            .map(lambda x: normalize_perturbation_label(x, self.control_label))
        )
        if self.control_label not in observed:
            raise ValueError(
                f"Control label '{self.control_label}' not present in data for dataset {self.dataset}."
            )

        split_payload = self._load_split_payload()
        for split_name in ("train", "val", "test"):
            split_values = {
                normalize_perturbation_label(v, self.control_label)
                for v in split_payload[split_name]
            }
            if not split_values:
                raise ValueError(
                    f"Split '{split_name}' is empty for dataset {self.dataset} ({self.split_json_path})."
                )
            if len(split_values.intersection(observed)) == 0:
                raise ValueError(
                    f"Split '{split_name}' has no perturbations present in dataset {self.dataset}."
                )

        self.adata_rna = adata

    def train_dataloader(self):  # pragma: no cover - not used directly by PRESAGEModel
        raise NotImplementedError(
            "PresageAnnDataDataModule is consumed directly by PRESAGEModel.fit()."
        )
