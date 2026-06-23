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
import ot
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLRegressor

from pfn_perturbation.models.base import BaseModel
from pfn_perturbation.models.transcriptomics.tabicl_multiview import (
    TABICL_REGRESSOR_DEFAULTS,
)
from pfn_perturbation.utils import to_dense_float32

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
    y_pca : bool
        If True (default), predict in PCA space and inverse-transform back.
        If False, predict gene expression directly (one TabICL per gene).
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
        y_pca: bool = True,
        ot_cost_metric: str = "sqeuclidean",
        ot_cost_scale: bool = False,
        ot_solver: str = "emd",
        ot_reg: float = 0.1,
        match_n_pca: int | None = None,
        pca_whiten: bool = False,
        scale_y: bool = False,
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
        self.y_pca = y_pca
        self.ot_cost_metric = ot_cost_metric
        self.ot_cost_scale = ot_cost_scale
        self.ot_solver = ot_solver
        self.ot_reg = ot_reg
        self.match_n_pca = match_n_pca
        self.pca_whiten = pca_whiten
        self.scale_y = scale_y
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
        cost_metric: str = "sqeuclidean",
        cost_scale: bool = False,
        solver: str = "emd",
        reg: float = 0.1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """OT matching via POT solver.

        Parameters
        ----------
        source_pca : np.ndarray
            (n_source, k) source-cell PCA scores to match from.
        target_pca : np.ndarray
            (n_target, k) target-cell PCA scores to match to.
        max_size : int
            Subsample cap on the source set before solving OT.
        cost_metric : str
            Distance metric for cost matrix (``"sqeuclidean"`` or ``"cosine"``).
        cost_scale : bool
            If True, StandardScaler on PCA before computing cost.
        solver : str
            ``"emd"`` (exact) or ``"sinkhorn"`` (entropic regularization).
        reg : float
            Sinkhorn regularization epsilon (ignored for emd).
        """
        n_src = len(source_pca)
        if n_src > max_size:
            rng = np.random.RandomState(42)
            src_subset = rng.choice(n_src, size=max_size, replace=False)
            source_sub = source_pca[src_subset]
        else:
            src_subset = np.arange(n_src)
            source_sub = source_pca

        # Optional scaling before cost computation
        if cost_scale:
            scaler = StandardScaler()
            source_sub = scaler.fit_transform(source_sub)
            target_pca = scaler.transform(target_pca)

        # Cost matrix
        M = ot.dist(source_sub, target_pca, metric=cost_metric)
        M = M / M.max()  # normalize for numerical stability

        # Uniform marginals
        a = np.ones(len(source_sub), dtype=np.float64) / len(source_sub)
        b = np.ones(len(target_pca), dtype=np.float64) / len(target_pca)

        if solver == "sinkhorn":
            T = ot.sinkhorn(a, b, M, reg=reg)
            # Dense plan: extract best match per target cell (argmax per column)
            col_ind = np.arange(T.shape[1])
            row_ind = T.argmax(axis=0)
        else:
            # Exact OT plan (sparse)
            T = ot.emd(a, b, M)
            row_ind, col_ind = np.nonzero(T)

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
        X_train : np.ndarray
            (n_matched, k) source ctrl PCA scores.
        Y_train : np.ndarray
            (n_matched, k) target ctrl PCA scores.
        X_test_dict : dict[str, np.ndarray]
            ``{key: (n_cells, k)}`` PCA scores to predict for.

        Returns
        -------
        ``{key: (n_cells, k)}`` predicted target PCA scores.
        """
        n_outputs = Y_train.shape[1]
        x_scaler = StandardScaler()
        X_train_s = x_scaler.fit_transform(X_train).astype(np.float32)

        predictions: dict[str, np.ndarray] = {
            key: np.zeros((Xt.shape[0], n_outputs), dtype=np.float32)
            for key, Xt in X_test_dict.items()
        }

        reg = TabICLRegressor(**self.tabicl_regressor_config)

        for j in range(n_outputs):
            y_j = Y_train[:, j].astype(np.float32).ravel()
            reg.fit(X_train_s, y_j, kv_cache=True)

            for key, Xt in X_test_dict.items():
                Xt_s = x_scaler.transform(Xt).astype(np.float32)
                pred = reg.predict(Xt_s)
                predictions[key][:, j] = np.asarray(pred, dtype=np.float32).ravel()

            if (j + 1) % self.log_progress_every_components == 0 or j == n_outputs - 1:
                log.info("  [TabICL] fitted component %d/%d", j + 1, n_outputs)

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

        drugs = sorted(d for d in adata.obs[drug_col].unique() if d != ctrl)
        log.info("Drugs (excl. control): %d", len(drugs))

        # --- Source control + drug cells ---
        src_ctrl_mask = (adata.obs[ct_col] == self.source_cell_type) & (
            adata.obs[drug_col] == ctrl
        )
        src_ctrl_dense = to_dense_float32(adata[src_ctrl_mask].X)
        log.info(
            "Source ctrl cells (%s): %d", self.source_cell_type, src_ctrl_dense.shape[0]
        )

        src_drug_cells: dict[str, np.ndarray] = {}
        src_empty_drugs: list[str] = []
        for drug in drugs:
            mask = (adata.obs[ct_col] == self.source_cell_type) & (
                adata.obs[drug_col] == drug
            )
            if mask.sum() == 0:
                src_empty_drugs.append(drug)
                continue
            src_drug_cells[drug] = to_dense_float32(adata[mask].X)
        if src_empty_drugs:
            log.info("Skipped %d drugs with 0 source cells", len(src_empty_drugs))
            drugs = [d for d in drugs if d not in src_empty_drugs]

        # --- Run per target cell type ---
        all_results: dict[str, Any] = {}
        global_step = 0
        # Accumulator: drug → [(target_ct, counts_array, n_cells), ...]
        drug_cell_preds: dict[str, list[tuple[str, np.ndarray, int]]] = {}

        for target_ct in self.target_cell_types:
            log.info("=" * 60)
            log.info("TARGET: %s", target_ct)

            # Target control cells
            tgt_ctrl_mask = (adata.obs[ct_col] == target_ct) & (
                adata.obs[drug_col] == ctrl
            )
            tgt_ctrl_dense = to_dense_float32(adata[tgt_ctrl_mask].X)
            log.info("Target ctrl cells: %d", tgt_ctrl_dense.shape[0])

            # Ground truth: mean log-normalized expression per drug (skip 0-cell drugs)
            # adata.X is already log-normalized, so mean(X) gives pseudobulk in
            # log-normalized space. logFC = mean(drug) - mean(ctrl).
            ctrl_pseudo = tgt_ctrl_dense.mean(axis=0)
            true_logfc: dict[str, np.ndarray] = {}
            skipped_drugs: list[str] = []
            for drug in drugs:
                drug_mask = (adata.obs[ct_col] == target_ct) & (
                    adata.obs[drug_col] == drug
                )
                n_cells = int(drug_mask.sum())
                if n_cells == 0:
                    skipped_drugs.append(drug)
                    continue
                drug_dense = to_dense_float32(adata[drug_mask].X)
                true_logfc[drug] = drug_dense.mean(axis=0) - ctrl_pseudo
            if skipped_drugs:
                log.info(
                    "Skipped %d drugs with 0 %s cells",
                    len(skipped_drugs),
                    target_ct,
                )
            eval_drugs = [d for d in drugs if d not in skipped_drugs]

            # --- Shared PCA on control cells ---
            # adata.X is already log-normalized; fit PCA directly.
            combined = np.vstack([src_ctrl_dense, tgt_ctrl_dense])
            pred_pca = PCA(n_components=self.n_pca)
            pred_pca.fit(combined)
            log.info(
                "Prediction PCA: %d components, %.1f%% variance",
                self.n_pca,
                pred_pca.explained_variance_ratio_.sum() * 100,
            )

            # Separate matching PCA if configured
            use_separate_match_pca = self.match_n_pca is not None or self.pca_whiten
            if use_separate_match_pca:
                match_n = self.match_n_pca or self.n_pca
                match_pca = PCA(n_components=match_n, whiten=self.pca_whiten)
                match_pca.fit(combined)
                log.info(
                    "Matching PCA: %d components, whiten=%s, %.1f%% variance",
                    match_n,
                    self.pca_whiten,
                    match_pca.explained_variance_ratio_.sum() * 100,
                )
            else:
                match_pca = pred_pca

            src_ctrl_pca = pred_pca.transform(src_ctrl_dense)
            tgt_ctrl_pca = pred_pca.transform(tgt_ctrl_dense)
            src_ctrl_match = match_pca.transform(src_ctrl_dense)
            tgt_ctrl_match = match_pca.transform(tgt_ctrl_dense)

            src_drug_pca: dict[str, np.ndarray] = {}
            for drug in eval_drugs:
                src_drug_pca[drug] = pred_pca.transform(src_drug_cells[drug])

            # --- Match (using matching PCA space) ---
            t0 = time.perf_counter()
            if self.matching_method == "nn":
                src_idx, tgt_idx = self._match_nn(src_ctrl_match, tgt_ctrl_match)
            elif self.matching_method == "ot":
                src_idx, tgt_idx = self._match_ot(
                    src_ctrl_match,
                    tgt_ctrl_match,
                    self.ot_max_size,
                    cost_metric=self.ot_cost_metric,
                    cost_scale=self.ot_cost_scale,
                    solver=self.ot_solver,
                    reg=self.ot_reg,
                )
            else:
                raise ValueError(f"Unknown matching_method: {self.matching_method!r}")
            log.info(
                "Matched %d pairs (%s) in %.1fs",
                len(src_idx),
                self.matching_method.upper(),
                time.perf_counter() - t0,
            )

            X_train = src_ctrl_pca[src_idx]
            if self.y_pca:
                Y_train = tgt_ctrl_pca[tgt_idx]
            else:
                Y_train = tgt_ctrl_dense[tgt_idx]

            # --- Optional Y scaling ---
            y_scaler = None
            if self.scale_y:
                y_scaler = StandardScaler()
                Y_train = y_scaler.fit_transform(Y_train)

            # --- TabICL prediction ---
            t0 = time.perf_counter()
            # Predict for all drugs + ctrl in one pass
            test_dict = {**src_drug_pca, "__ctrl__": src_ctrl_pca}
            pca_preds = self._predict_per_component(X_train, Y_train, test_dict)

            # Inverse Y scaling if applied
            if y_scaler is not None:
                for key in pca_preds:
                    pca_preds[key] = y_scaler.inverse_transform(pca_preds[key])
            log.info("TabICL prediction done in %.1fs", time.perf_counter() - t0)

            # --- Map predictions to gene space → pseudobulk logFC ---
            if self.y_pca:
                # Inverse PCA returns to the same log-normalized space as adata.X.
                pred_ctrl = pred_pca.inverse_transform(pca_preds["__ctrl__"])
            else:
                # Already in gene space — no inverse transform needed.
                pred_ctrl = pca_preds["__ctrl__"]
            pred_ctrl_pseudo = pred_ctrl.mean(axis=0)

            pred_logfc: dict[str, np.ndarray] = {}
            pred_lognorm: dict[str, np.ndarray] = {}
            for drug in eval_drugs:
                if self.y_pca:
                    pred_drug = pred_pca.inverse_transform(pca_preds[drug])
                else:
                    pred_drug = pca_preds[drug]
                pred_lognorm[drug] = pred_drug
                pred_logfc[drug] = pred_drug.mean(axis=0) - pred_ctrl_pseudo

            # Store control predictions too
            pred_lognorm[self.control_label] = pred_ctrl

            # Accumulate per-drug cell-level predictions (for saving)
            for drug_key, lognorm_arr in pred_lognorm.items():
                n_cells = lognorm_arr.shape[0]
                drug_cell_preds.setdefault(drug_key, []).append(
                    (target_ct, lognorm_arr, n_cells)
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

        # --- Save metrics artifact ---
        artifact_path = output_dir / "cellmatch_results.pkl"
        with open(artifact_path, "wb") as f:
            pickle.dump(all_results, f)
        log.info("Saved results to %s", artifact_path)

        # --- Save cell-level predictions as h5ad (one per drug) ---
        self._save_cell_predictions(
            drug_cell_preds, adata.var_names, output_dir / "predictions"
        )

        return all_results

    @staticmethod
    def _save_cell_predictions(
        drug_cell_preds: dict[str, list[tuple[str, np.ndarray, int]]],
        var_names: Any,
        pred_dir: Path,
    ) -> None:
        """Save per-drug cell-level predicted counts as h5ad files.

        One h5ad per drug, containing predicted expression for all target
        cell types (rows = predicted cells, columns = genes).  The
        ``obs`` dataframe carries ``predicted_cell_type`` so downstream
        evaluation can stratify by cell type.
        """
        import anndata as ad
        from scipy.sparse import csr_matrix

        pred_dir.mkdir(parents=True, exist_ok=True)

        for drug, target_entries in drug_cell_preds.items():
            arrays, obs_ct = [], []
            for target_ct, counts, n_cells in target_entries:
                arrays.append(counts)
                obs_ct.extend([target_ct] * n_cells)

            X = np.vstack(arrays)
            obs = {"predicted_cell_type": obs_ct, "sm_name": [drug] * len(obs_ct)}
            pred_adata = ad.AnnData(
                X=csr_matrix(X.astype(np.float32)),
                obs=obs,
                var={"gene": list(var_names)},
            )
            pred_adata.var_names = list(var_names)
            safe_drug = drug.replace(" ", "_").replace("/", "_")
            pred_adata.write_h5ad(pred_dir / f"{safe_drug}.h5ad")

        log.info(
            "Saved cell-level predictions for %d drugs to %s",
            len(drug_cell_preds),
            pred_dir,
        )

    # ------------------------------------------------------------------
    # Checkpoint stub (called by train.py)
    # ------------------------------------------------------------------
    def save_checkpoint(self, output_dir: str | Path, **kwargs: Any) -> None:
        """No-op: cell-match models have no persistent weights to save."""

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
