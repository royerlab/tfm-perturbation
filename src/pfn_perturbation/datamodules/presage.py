"""Datamodule for PRESAGE runs on preprocessed AnnData + explicit split JSON."""

from __future__ import annotations

from pathlib import Path

import anndata as ad  # type: ignore[import-untyped]
import pytorch_lightning as pl

from pfn_perturbation.utils import load_split_json, normalize_perturbation_label


class PresageAnnDataDataModule(pl.LightningDataModule):
    """Minimal datamodule exposing fields required by PRESAGEModel.fit().

    When ``test_data_file_path`` is set, the test split's rows are replaced
    with data from the test h5ad (cross-donor evaluation).  Models see one
    merged adata and require no code changes.
    """

    def __init__(
        self,
        dataset: str,
        data_file_path: str,
        split_json_path: str,
        split_id: int = 0,
        perturbation_col: str = "perturbation",
        control_label: str = "control",
        test_data_file_path: str | None = None,
        batch_size: int = 128,
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.data_file_path = data_file_path
        self.split_json_path = split_json_path
        self.split_id = int(split_id)
        self.perturbation_col = perturbation_col
        self.control_label = control_label
        self.test_data_file_path = (
            str(test_data_file_path)
            if test_data_file_path not in (None, "", "null", "None")
            else None
        )
        self.batch_size = int(batch_size)
        self.adata_rna: ad.AnnData | None = None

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

    def _merge_test_adata(
        self, adata: ad.AnnData, test_adata: ad.AnnData, test_perts: set[str]
    ) -> ad.AnnData:
        """Replace test perturbation rows in *adata* with rows from *test_adata*."""
        pert_col = self._resolve_perturbation_column(adata)
        test_pert_col = self._resolve_perturbation_column(test_adata)

        # Normalize labels for matching
        def _norm(x: str) -> str:
            return normalize_perturbation_label(x, self.control_label)

        main_norm = adata.obs[pert_col].astype(str).map(_norm)
        test_norm = test_adata.obs[test_pert_col].astype(str).map(_norm)

        # Keep train/val rows from main adata (everything NOT in test_perts)
        keep_mask = ~main_norm.isin(test_perts)
        main_kept = adata[keep_mask].copy()

        # Take test rows from test adata
        test_mask = test_norm.isin(test_perts)
        test_rows = test_adata[test_mask].copy()

        # Align to common genes (inner join)
        common_genes = sorted(set(main_kept.var_names) & set(test_rows.var_names))
        main_kept = main_kept[:, common_genes].copy()
        test_rows = test_rows[:, common_genes].copy()

        merged = ad.concat([main_kept, test_rows], join="inner")
        merged.obs_names_make_unique()

        n_train_val = main_kept.n_obs
        n_test = test_rows.n_obs
        print(
            f"Cross-donor merge: {n_train_val} train/val rows + {n_test} test rows "
            f"= {merged.n_obs} total, {len(common_genes)} genes"
        )
        return merged

    def setup(self, stage: str | None = None) -> None:
        """Load and prepare the AnnData objects for the requested stage."""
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

        # --- Cross-donor merge ---
        if self.test_data_file_path is not None:
            test_path = Path(self.test_data_file_path)
            if not test_path.exists():
                raise FileNotFoundError(f"Test AnnData file not found: {test_path}")
            print(f"Loading test data from {test_path}")
            test_adata = ad.read_h5ad(test_path)
            if "gene_name" not in test_adata.var.columns:
                test_adata.var["gene_name"] = test_adata.var_names.astype(str)
            test_adata.var_names_make_unique()

            # Identify test perturbation names from split
            split_payload = self._load_split_payload()
            test_perts = {
                normalize_perturbation_label(p, self.control_label)
                for p in split_payload["test"]
            } - {self.control_label}

            adata = self._merge_test_adata(adata, test_adata, test_perts)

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
        """Not used: PRESAGEModel.fit() consumes this datamodule directly."""
        raise NotImplementedError(
            "PresageAnnDataDataModule is consumed directly by PRESAGEModel.fit()."
        )
