"""Zero-shot cross-cell-type drug response prediction via cell matching + TabICL.

1. Fit shared PCA on combined control cells (source + target)
2. Match source → target control cells via NN or OT in PCA space
3. Train TabICL per-PCA-component on matched pairs
4. Predict for drug-perturbed source cells → inverse PCA → gene space
"""

from __future__ import annotations

import logging
import pickle
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLRegressor

from ops_multi_modal.models.base import BaseModel
from ops_multi_modal.models.transcriptomics.tabicl_multiview import (
    TABICL_REGRESSOR_DEFAULTS,
)
from ops_multi_modal.utils import to_dense_float32

log = logging.getLogger(__name__)


class TabICLCellMatchModel(BaseModel):
    """Zero-shot cross-cell-type drug response prediction.

    Trains on matched control cell pairs (source → target) in PCA space,
    then predicts drug-perturbed target profiles from source drug cells.

    Parameters
    ----------
    data_file_path : str
        Path to single-cell h5ad file (raw counts).
    source_cell_type : str
        Source cell type label (e.g. ``"t cell"``).
    target_cell_types : list[str]
        Target cell type labels to predict for.
    cell_type_col : str
        Column in ``obs`` for cell type annotation.
    drug_col : str
        Column in ``obs`` for drug/perturbation annotation.
    control_label : str
        Label for control (vehicle) condition.
    matching_method : str
        Cell matching strategy: ``"nn"`` (nearest-neighbor) or ``"ot"``
        (optimal transport via linear sum assignment).
    ot_max_size : int
        Maximum source cells for OT cost matrix (subsampled if larger).
    n_pca : int
        Number of shared PCA components.
    tabicl_regressor : Mapping or None
        Overrides for :class:`TabICLRegressor` constructor. Merged with
        ``TABICL_REGRESSOR_DEFAULTS``.
    log_progress_every_components : int
        Log progress every N PCA components during TabICL fitting.
    batch_size : int
        Unused (train.py compatibility).
    max_epochs : int
        Unused (train.py compatibility).
    accelerator : str
        Unused (train.py compatibility).
    devices : str or int
        Unused (train.py compatibility).
    """

    def __init__(
        self,
        data_file_path: str = "",
        source_cell_type: str = "t cell",
        target_cell_types: list[str] | None = None,
        cell_type_col: str = "broad_cell_class",
        drug_col: str = "sm_name",
        control_label: str = "Dimethyl Sulfoxide",
        matching_method: str = "ot",
        ot_max_size: int = 2000,
        n_pca: int = 50,
        tabicl_regressor: Mapping[str, Any] | None = None,
        log_progress_every_components: int = 10,
        # train.py compatibility stubs
        modality: str = "transcriptomics",
        batch_size: int = 128,
        max_epochs: int = 1,
        accelerator: str = "auto",
        devices: str | int = "auto",
        **kwargs: Any,
    ) -> None:
        super().__init__(modality=modality)
        self.data_file_path = data_file_path
        self.source_cell_type = source_cell_type
        self.target_cell_types = target_cell_types or []
        self.cell_type_col = cell_type_col
        self.drug_col = drug_col
        self.control_label = control_label
        self.matching_method = matching_method
        self.ot_max_size = ot_max_size
        self.n_pca = n_pca
        self.tabicl_regressor_config = self._coerce_regressor_config(tabicl_regressor)
        self.log_progress_every_components = log_progress_every_components

    # ------------------------------------------------------------------
    # Config coercion
    # ------------------------------------------------------------------
    @staticmethod
    def _coerce_regressor_config(
        config: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Merge user overrides with defaults, coerce types."""
        if config is None:
            resolved: dict[str, Any] = {}
        else:
            # Handle OmegaConf DictConfig transparently
            try:
                from omegaconf import DictConfig, OmegaConf

                if isinstance(config, DictConfig):
                    container = OmegaConf.to_container(config, resolve=True)
                    if not isinstance(container, dict):
                        raise TypeError("tabicl_regressor must resolve to a mapping.")
                    resolved = dict(container)
                else:
                    resolved = dict(config)
            except ImportError:
                resolved = dict(config)

        merged = {**TABICL_REGRESSOR_DEFAULTS, **resolved}
        merged["n_estimators"] = int(merged["n_estimators"])
        return merged

    # ------------------------------------------------------------------
    # Cell matching
    # ------------------------------------------------------------------
    @staticmethod
    def _match_nn(
        source_pca: np.ndarray, target_pca: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Nearest-neighbor matching: for each target cell find nearest source.

        Returns
        -------
        src_idx, tgt_idx : arrays of matched indices (equal length).
        """
        nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
        nn.fit(source_pca)
        _, indices = nn.kneighbors(target_pca)
        return indices.ravel(), np.arange(len(target_pca))

    @staticmethod
    def _match_ot(
        source_pca: np.ndarray,
        target_pca: np.ndarray,
        max_size: int = 2000,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Optimal transport matching via linear sum assignment.

        Subsamples source to *max_size* if needed.

        Returns
        -------
        src_idx, tgt_idx : arrays of matched indices (equal length).
        """
        n_src = len(source_pca)
        if n_src > max_size:
            rng = np.random.RandomState(42)
            src_subset = rng.choice(n_src, size=max_size, replace=False)
            source_sub = source_pca[src_subset]
        else:
            src_subset = np.arange(n_src)
            source_sub = source_pca

        cost = cdist(source_sub, target_pca, metric="euclidean")
        row_ind, col_ind = linear_sum_assignment(cost)
        return src_subset[row_ind], col_ind

    # ------------------------------------------------------------------
    # Per-component TabICL prediction
    # ------------------------------------------------------------------
    def _predict_per_component(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_test_dict: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Train TabICL per PCA component and predict for each test set.

        Parameters
        ----------
        X_train : (n_matched, k) source ctrl PCA scores.
        Y_train : (n_matched, k) target ctrl PCA scores.
        X_test_dict : ``{key: (n_cells, k)}`` PCA scores to predict for.

        Returns
        -------
        ``{key: (n_cells, k)}`` predicted target PCA scores.
        """
        n_pca = self.n_pca
        x_scaler = StandardScaler()
        X_train_s = x_scaler.fit_transform(X_train).astype(np.float32)

        predictions: dict[str, np.ndarray] = {
            key: np.zeros((Xt.shape[0], n_pca), dtype=np.float32)
            for key, Xt in X_test_dict.items()
        }

        reg = TabICLRegressor(**self.tabicl_regressor_config)

        for j in range(n_pca):
            y_j = Y_train[:, j].astype(np.float32).ravel()
            reg.fit(X_train_s, y_j, kv_cache=True)

            for key, Xt in X_test_dict.items():
                Xt_s = x_scaler.transform(Xt).astype(np.float32)
                pred = reg.predict(Xt_s)
                predictions[key][:, j] = np.asarray(pred, dtype=np.float32).ravel()

            if (
                (j + 1) % self.log_progress_every_components == 0
                or j == n_pca - 1
            ):
                log.info("  [TabICL] fitted component %d/%d", j + 1, n_pca)

        return predictions

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def fit(
        self,
        output_dir: str | Path,
        datamodule: Any = None,
        seed: int = 42,
        logger: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run the full cell-match + TabICL prediction pipeline.

        Parameters
        ----------
        output_dir : str or Path
            Directory for artifacts.
        datamodule : optional
            If provided and has ``adata_rna``, uses that instead of
            ``data_file_path``.
        seed : int
            Random seed.
        logger : optional
            Lightning-style logger for metric logging.
        **kwargs
            Absorbed for train.py compatibility.

        Returns
        -------
        dict
            Results with per-target, per-drug R² and Pearson metrics.
        """
        import scanpy as sc

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.random.seed(seed)

        # --- Load data ---
        if datamodule is not None and hasattr(datamodule, "adata_rna"):
            adata = datamodule.adata_rna
            log.info("Using adata from datamodule: %s", adata.shape)
        else:
            adata = sc.read_h5ad(self.data_file_path)
            log.info("Loaded %s: %s", self.data_file_path, adata.shape)

        ct_col = self.cell_type_col
        drug_col = self.drug_col
        ctrl = self.control_label

        drugs = sorted(
            d for d in adata.obs[drug_col].unique() if d != ctrl
        )
        log.info("Drugs (excl. control): %d", len(drugs))

        # --- Source control + drug cells ---
        src_ctrl_mask = (
            (adata.obs[ct_col] == self.source_cell_type)
            & (adata.obs[drug_col] == ctrl)
        )
        src_ctrl_dense = to_dense_float32(adata[src_ctrl_mask].X)
        log.info("Source ctrl cells (%s): %d", self.source_cell_type, src_ctrl_dense.shape[0])

        src_drug_cells: dict[str, np.ndarray] = {}
        src_empty_drugs: list[str] = []
        for drug in drugs:
            mask = (
                (adata.obs[ct_col] == self.source_cell_type)
                & (adata.obs[drug_col] == drug)
            )
            if mask.sum() == 0:
                src_empty_drugs.append(drug)
                continue
            src_drug_cells[drug] = to_dense_float32(adata[mask].X)
        if src_empty_drugs:
            log.info(
                "Skipped %d drugs with 0 source cells", len(src_empty_drugs)
            )
            drugs = [d for d in drugs if d not in src_empty_drugs]

        # --- Run per target cell type ---
        all_results: dict[str, Any] = {}
        global_step = 0

        for target_ct in self.target_cell_types:
            log.info("=" * 60)
            log.info("TARGET: %s", target_ct)

            # Target control cells
            tgt_ctrl_mask = (
                (adata.obs[ct_col] == target_ct)
                & (adata.obs[drug_col] == ctrl)
            )
            tgt_ctrl_dense = to_dense_float32(adata[tgt_ctrl_mask].X)
            log.info("Target ctrl cells: %d", tgt_ctrl_dense.shape[0])

            # Ground truth: pseudobulk logFC per drug (skip drugs with 0 target cells)
            ctrl_pseudo_log1p = np.log1p(tgt_ctrl_dense.mean(axis=0))
            true_logfc: dict[str, np.ndarray] = {}
            skipped_drugs: list[str] = []
            for drug in drugs:
                drug_mask = (
                    (adata.obs[ct_col] == target_ct)
                    & (adata.obs[drug_col] == drug)
                )
                n_cells = int(drug_mask.sum())
                if n_cells == 0:
                    skipped_drugs.append(drug)
                    continue
                drug_dense = to_dense_float32(adata[drug_mask].X)
                true_logfc[drug] = (
                    np.log1p(drug_dense.mean(axis=0)) - ctrl_pseudo_log1p
                )
            if skipped_drugs:
                log.info(
                    "Skipped %d drugs with 0 %s cells",
                    len(skipped_drugs),
                    target_ct,
                )
            eval_drugs = [d for d in drugs if d not in skipped_drugs]

            # --- Shared PCA on control cells ---
            combined_log1p = np.log1p(
                np.vstack([src_ctrl_dense, tgt_ctrl_dense])
            )
            pca = PCA(n_components=self.n_pca)
            pca.fit(combined_log1p)
            log.info(
                "Shared PCA: %d components, %.1f%% variance",
                self.n_pca,
                pca.explained_variance_ratio_.sum() * 100,
            )

            src_ctrl_pca = pca.transform(np.log1p(src_ctrl_dense))
            tgt_ctrl_pca = pca.transform(np.log1p(tgt_ctrl_dense))

            src_drug_pca: dict[str, np.ndarray] = {}
            for drug in eval_drugs:
                src_drug_pca[drug] = pca.transform(
                    np.log1p(src_drug_cells[drug])
                )

            # --- Match ---
            t0 = time.perf_counter()
            if self.matching_method == "nn":
                src_idx, tgt_idx = self._match_nn(src_ctrl_pca, tgt_ctrl_pca)
            elif self.matching_method == "ot":
                src_idx, tgt_idx = self._match_ot(
                    src_ctrl_pca, tgt_ctrl_pca, self.ot_max_size
                )
            else:
                raise ValueError(
                    f"Unknown matching_method: {self.matching_method!r}"
                )
            log.info(
                "Matched %d pairs (%s) in %.1fs",
                len(src_idx),
                self.matching_method.upper(),
                time.perf_counter() - t0,
            )

            X_train = src_ctrl_pca[src_idx]
            Y_train = tgt_ctrl_pca[tgt_idx]

            # --- TabICL prediction ---
            t0 = time.perf_counter()
            # Predict for all drugs + ctrl in one pass
            test_dict = {**src_drug_pca, "__ctrl__": src_ctrl_pca}
            pca_preds = self._predict_per_component(X_train, Y_train, test_dict)
            log.info("TabICL prediction done in %.1fs", time.perf_counter() - t0)

            # --- Inverse PCA → gene space → pseudobulk logFC ---
            pred_ctrl_gene = pca.inverse_transform(pca_preds["__ctrl__"])
            pred_ctrl_pseudo = np.expm1(pred_ctrl_gene).clip(min=0).mean(axis=0)
            pred_ctrl_pseudo_log1p = np.log1p(pred_ctrl_pseudo)

            pred_logfc: dict[str, np.ndarray] = {}
            for drug in eval_drugs:
                pred_drug_gene = pca.inverse_transform(pca_preds[drug])
                pred_drug_pseudo = np.expm1(pred_drug_gene).clip(min=0).mean(axis=0)
                pred_logfc[drug] = (
                    np.log1p(pred_drug_pseudo) - pred_ctrl_pseudo_log1p
                )

            # --- Evaluate ---
            r2s, pearson_corrs = [], []
            for drug in eval_drugs:
                r2 = float(r2_score(true_logfc[drug], pred_logfc[drug]))
                corr = float(np.corrcoef(true_logfc[drug], pred_logfc[drug])[0, 1])
                r2s.append(r2)
                pearson_corrs.append(corr)
                log.info("  %-30s  R²=%.4f  Pearson=%.4f", drug, r2, corr)

                # Log per-drug metrics
                global_step += 1
                self._log_metrics(
                    logger,
                    self._build_metric_log_payload(
                        f"cellmatch/{target_ct}",
                        {drug + "/r2": r2, drug + "/pearson": corr},
                    ),
                    step=global_step,
                )

            mean_r2 = float(np.mean(r2s))
            mean_pearson = float(np.mean(pearson_corrs))
            log.info(
                "  %s MEAN: R²=%.4f  Pearson=%.4f",
                target_ct,
                mean_r2,
                mean_pearson,
            )

            global_step += 1
            self._log_metrics(
                logger,
                self._build_metric_log_payload(
                    f"cellmatch/{target_ct}",
                    {"mean_r2": mean_r2, "mean_pearson": mean_pearson},
                ),
                step=global_step,
            )

            all_results[target_ct] = {
                "mean_r2": mean_r2,
                "mean_pearson": mean_pearson,
                "per_drug_r2": dict(zip(eval_drugs, r2s)),
                "per_drug_pearson": dict(zip(eval_drugs, pearson_corrs)),
                "n_drugs_evaluated": len(eval_drugs),
                "n_drugs_skipped": len(skipped_drugs),
            }

        # --- Save artifact ---
        artifact_path = output_dir / "cellmatch_results.pkl"
        with open(artifact_path, "wb") as f:
            pickle.dump(all_results, f)
        log.info("Saved results to %s", artifact_path)

        return all_results

    # ------------------------------------------------------------------
    # BaseModel abstract stubs
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Not used — fitting is done in :meth:`fit`."""
        del kwargs
        return {"output": x, "embedding": x}

    def get_representation(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Not used — fitting is done in :meth:`fit`."""
        del kwargs
        return x

    def compute_loss(
        self, batch: dict[str, torch.Tensor], training: bool = True
    ) -> dict[str, torch.Tensor]:
        """Not used — fitting is done in :meth:`fit`."""
        del training
        return {"loss": batch.get("loss", torch.tensor(0.0))}
