"""Cross-cell-type drug response prediction via cell matching + NB regressor.

1. Fit shared PCA on combined control cells (source + target)
2. Match source -> target control cells via NN or OT in PCA space
3. Train MLP with NB loss: source PCA -> target gene counts
4. Predict for drug-perturbed source cells -> log-normalized gene space
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import ot
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ops_multi_modal.models.base import BaseModel
from ops_multi_modal.utils import to_dense_float32

log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# NB loss
# ------------------------------------------------------------------
def nb_nll(
    y: torch.Tensor,
    mu: torch.Tensor,
    theta: torch.Tensor,
) -> torch.Tensor:
    """Negative Binomial negative log-likelihood (mean-reduced).

    Parameters
    ----------
    y : torch.Tensor
        Observed counts ``(batch, genes)``, non-negative (continuous OK).
    mu : torch.Tensor
        Predicted mean rate ``(batch, genes)``, positive.
    theta : torch.Tensor
        Dispersion ``(genes,)``, positive (larger = less overdispersion).

    Returns
    -------
    torch.Tensor
        Scalar mean NLL.
    """
    eps = 1e-8
    mu = mu.clamp(min=eps)
    theta = theta.clamp(min=eps)

    log_theta_mu = torch.log(theta + mu)
    nll = (
        -torch.lgamma(y + theta)
        + torch.lgamma(theta)
        + torch.lgamma(y + 1.0)
        - theta * torch.log(theta)
        - y * torch.log(mu)
        + (theta + y) * log_theta_mu
    )
    return nll.mean()


# ------------------------------------------------------------------
# MLP
# ------------------------------------------------------------------
class GeneExpressionMLP(nn.Module):
    """MLP mapping PCA embedding to ``log(mu)`` per gene.

    Parameters
    ----------
    n_input : int
        Input dimension (number of PCA components).
    n_output : int
        Output dimension (number of genes).
    hidden_dims : list[int] or None
        Hidden layer widths.  Defaults to ``[256]``.
    dropout : float
        Dropout rate between hidden layers.
    """

    def __init__(
        self,
        n_input: int,
        n_output: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        hidden_dims = hidden_dims or [256]
        layers: list[nn.Module] = []
        prev = n_input
        for h in hidden_dims:
            layers.extend(
                [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            )
            prev = h
        layers.append(nn.Linear(prev, n_output))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``log(mu)`` per gene."""
        return self.net(x)


# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------
class NBCellMatchModel(BaseModel):
    """Cross-cell-type drug response prediction with NB regressor.

    Same cell matching pipeline as ``TabICLCellMatchModel``, but replaces
    per-component TabICL with an MLP trained under Negative Binomial
    likelihood.  The MLP maps source PCA embeddings directly to gene-level
    NB rate parameters; one dispersion parameter per gene is learned
    jointly.

    Parameters
    ----------
    data_file_path : str
        Path to single-cell h5ad file (log-normalized counts in ``.X``).
    source_cell_type : str
        Source cell type label.
    target_cell_types : list[str]
        Target cell type labels to predict for.
    cell_type_col : str
        Column in ``obs`` for cell type annotation.
    drug_col : str
        Column in ``obs`` for drug/perturbation annotation.
    control_label : str
        Label for control (vehicle) condition.
    matching_method : str
        ``"nn"`` (nearest-neighbor) or ``"ot"`` (optimal transport).
    ot_max_size : int
        Maximum source cells for OT cost matrix.
    n_pca : int
        Number of shared PCA components.
    hidden_dims : list[int] or None
        MLP hidden layer widths.  Defaults to ``[256]``.
    dropout : float
        Dropout probability.
    lr : float
        Learning rate for Adam.
    weight_decay : float
        L2 regularisation.
    n_epochs : int
        Training epochs for the NB-MLP.
    train_batch_size : int
        Mini-batch size during training.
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
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        n_epochs: int = 200,
        train_batch_size: int = 256,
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
        self.hidden_dims = list(hidden_dims) if hidden_dims else [256]
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.n_epochs = n_epochs
        self.train_batch_size = train_batch_size

    # ------------------------------------------------------------------
    # Cell matching
    # ------------------------------------------------------------------
    @staticmethod
    def _match_nn(
        source_pca: np.ndarray,
        target_pca: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Nearest-neighbour matching (1-NN from target to source)."""
        nn_model = NearestNeighbors(n_neighbors=1, algorithm="auto")
        nn_model.fit(source_pca)
        _, indices = nn_model.kneighbors(target_pca)
        return indices.ravel(), np.arange(len(target_pca))

    @staticmethod
    def _match_ot(
        source_pca: np.ndarray,
        target_pca: np.ndarray,
        max_size: int = 2000,
    ) -> tuple[np.ndarray, np.ndarray]:
        """OT matching via POT exact solver (network simplex)."""
        n_src = len(source_pca)
        if n_src > max_size:
            rng = np.random.RandomState(42)
            src_subset = rng.choice(n_src, size=max_size, replace=False)
            source_sub = source_pca[src_subset]
        else:
            src_subset = np.arange(n_src)
            source_sub = source_pca

        M = ot.dist(source_sub, target_pca, metric="sqeuclidean")
        M = M / M.max()
        a = np.ones(len(source_sub), dtype=np.float64) / len(source_sub)
        b = (
            np.ones(len(target_pca), dtype=np.float64)
            / len(target_pca)
        )
        T = ot.emd(a, b, M)
        row_ind, col_ind = np.nonzero(T)
        return src_subset[row_ind], col_ind

    # ------------------------------------------------------------------
    # NB-MLP training & prediction
    # ------------------------------------------------------------------
    def _train_nb_regressor(
        self,
        X_train: np.ndarray,
        Y_train_lognorm: np.ndarray,
        device: torch.device,
    ) -> tuple[GeneExpressionMLP, nn.Parameter, StandardScaler]:
        """Train MLP + per-gene dispersion with NB loss.

        Parameters
        ----------
        X_train : np.ndarray
            Source PCA scores ``(n_matched, n_pca)``.
        Y_train_lognorm : np.ndarray
            Target log-normalized expression ``(n_matched, n_genes)``.
        device : torch.device
            Compute device.

        Returns
        -------
        mlp, log_theta, x_scaler
        """
        n_genes = Y_train_lognorm.shape[1]

        # Standardise inputs
        x_scaler = StandardScaler()
        X_s = x_scaler.fit_transform(X_train).astype(np.float32)

        # Targets in count space (inverse log1p)
        Y_counts = np.expm1(Y_train_lognorm).clip(min=0).astype(
            np.float32
        )

        # Build MLP
        mlp = GeneExpressionMLP(
            n_input=X_train.shape[1],
            n_output=n_genes,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(device)

        # Initialise last-layer bias to log(mean counts)
        with torch.no_grad():
            mean_counts = Y_counts.mean(axis=0)
            mlp.net[-1].bias.copy_(
                torch.from_numpy(
                    np.log(mean_counts + 1e-8).astype(np.float32)
                )
            )

        log_theta = nn.Parameter(
            torch.full(
                (n_genes,), float(np.log(10.0)), device=device
            )
        )

        optimizer = torch.optim.Adam(
            [*mlp.parameters(), log_theta],
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(X_s), torch.from_numpy(Y_counts)
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
        )

        mlp.train()
        for epoch in range(self.n_epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                log_mu = mlp(xb).clamp(-30, 30)
                mu = torch.exp(log_mu)
                theta = torch.exp(log_theta.clamp(-10, 10))
                loss = nb_nll(yb, mu, theta)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [*mlp.parameters(), log_theta], 1.0
                )
                optimizer.step()
                epoch_loss += loss.item() * len(xb)

            if (epoch + 1) % 50 == 0 or epoch == 0:
                log.info(
                    "  [NB-MLP] epoch %d/%d  loss=%.4f",
                    epoch + 1,
                    self.n_epochs,
                    epoch_loss / len(dataset),
                )

        mlp.eval()
        return mlp, log_theta, x_scaler

    @torch.no_grad()
    def _predict_nb(
        self,
        mlp: GeneExpressionMLP,
        x_scaler: StandardScaler,
        X_test_dict: dict[str, np.ndarray],
        device: torch.device,
    ) -> dict[str, np.ndarray]:
        """Predict log-normalized gene expression for test sets.

        Parameters
        ----------
        mlp : GeneExpressionMLP
            Trained MLP.
        x_scaler : StandardScaler
            Fitted input scaler.
        X_test_dict : dict[str, np.ndarray]
            ``{key: (n_cells, n_pca)}`` PCA scores to predict for.
        device : torch.device
            Compute device.

        Returns
        -------
        dict[str, np.ndarray]
            ``{key: (n_cells, n_genes)}`` predicted log-normalized expr.
        """
        preds: dict[str, np.ndarray] = {}
        for key, Xt in X_test_dict.items():
            Xs = x_scaler.transform(Xt).astype(np.float32)
            log_mu = mlp(
                torch.from_numpy(Xs).to(device)
            ).clamp(-30, 30)
            mu = torch.exp(log_mu)
            preds[key] = torch.log1p(mu).cpu().numpy()
        return preds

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
        """Run cell-match + NB regressor pipeline.

        Parameters
        ----------
        output_dir : str or Path
            Directory for artifacts.
        datamodule : optional
            If has ``adata_rna``, uses that instead of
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
            Per-target, per-drug R-squared and Pearson metrics.
        """
        import scanpy as sc

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.random.seed(seed)
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # --- Load data ---
        if datamodule is not None and hasattr(datamodule, "adata_rna"):
            adata = datamodule.adata_rna
        else:
            adata = sc.read_h5ad(self.data_file_path)
        log.info("Data: %s", adata.shape)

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
        log.info(
            "Source ctrl (%s): %d",
            self.source_cell_type,
            len(src_ctrl_dense),
        )

        src_drug_cells: dict[str, np.ndarray] = {}
        empty: list[str] = []
        for drug in drugs:
            mask = (
                (adata.obs[ct_col] == self.source_cell_type)
                & (adata.obs[drug_col] == drug)
            )
            if mask.sum() == 0:
                empty.append(drug)
                continue
            src_drug_cells[drug] = to_dense_float32(adata[mask].X)
        if empty:
            log.info(
                "Skipped %d drugs with 0 source cells", len(empty)
            )
        drugs = [d for d in drugs if d not in empty]

        # --- Per target cell type ---
        all_results: dict[str, Any] = {}
        global_step = 0
        drug_cell_preds: dict[
            str, list[tuple[str, np.ndarray, int]]
        ] = {}

        for target_ct in self.target_cell_types:
            log.info("=" * 60)
            log.info("TARGET: %s", target_ct)

            tgt_ctrl_mask = (
                (adata.obs[ct_col] == target_ct)
                & (adata.obs[drug_col] == ctrl)
            )
            tgt_ctrl_dense = to_dense_float32(
                adata[tgt_ctrl_mask].X
            )
            log.info("Target ctrl cells: %d", len(tgt_ctrl_dense))
            ctrl_pseudo = tgt_ctrl_dense.mean(axis=0)

            true_logfc: dict[str, np.ndarray] = {}
            skipped: list[str] = []
            for drug in drugs:
                mask = (
                    (adata.obs[ct_col] == target_ct)
                    & (adata.obs[drug_col] == drug)
                )
                if mask.sum() == 0:
                    skipped.append(drug)
                    continue
                drug_dense = to_dense_float32(adata[mask].X)
                true_logfc[drug] = (
                    drug_dense.mean(axis=0) - ctrl_pseudo
                )
            if skipped:
                log.info(
                    "Skipped %d drugs with 0 %s cells",
                    len(skipped),
                    target_ct,
                )
            eval_drugs = [d for d in drugs if d not in skipped]

            # --- Shared PCA ---
            combined = np.vstack([src_ctrl_dense, tgt_ctrl_dense])
            pca = PCA(n_components=self.n_pca)
            pca.fit(combined)
            log.info(
                "PCA: %d comps, %.1f%% var",
                self.n_pca,
                pca.explained_variance_ratio_.sum() * 100,
            )

            src_ctrl_pca = pca.transform(src_ctrl_dense)
            tgt_ctrl_pca = pca.transform(tgt_ctrl_dense)
            src_drug_pca = {
                d: pca.transform(src_drug_cells[d])
                for d in eval_drugs
            }

            # --- Match ---
            t0 = time.perf_counter()
            if self.matching_method == "nn":
                src_idx, tgt_idx = self._match_nn(
                    src_ctrl_pca, tgt_ctrl_pca
                )
            elif self.matching_method == "ot":
                src_idx, tgt_idx = self._match_ot(
                    src_ctrl_pca, tgt_ctrl_pca, self.ot_max_size
                )
            else:
                raise ValueError(
                    f"Unknown matching_method: "
                    f"{self.matching_method!r}"
                )
            log.info(
                "Matched %d pairs (%s) in %.1fs",
                len(src_idx),
                self.matching_method.upper(),
                time.perf_counter() - t0,
            )

            X_train = src_ctrl_pca[src_idx]
            Y_train = tgt_ctrl_dense[tgt_idx]  # gene space

            # --- Train NB regressor ---
            t0 = time.perf_counter()
            mlp, log_theta, x_scaler = self._train_nb_regressor(
                X_train, Y_train, device
            )
            log.info(
                "NB-MLP trained in %.1fs",
                time.perf_counter() - t0,
            )

            # --- Predict ---
            test_dict = {**src_drug_pca, "__ctrl__": src_ctrl_pca}
            pred_lognorm = self._predict_nb(
                mlp, x_scaler, test_dict, device
            )

            pred_ctrl_pseudo = pred_lognorm["__ctrl__"].mean(axis=0)
            pred_logfc: dict[str, np.ndarray] = {}
            for drug in eval_drugs:
                pred_logfc[drug] = (
                    pred_lognorm[drug].mean(axis=0) - pred_ctrl_pseudo
                )
                drug_cell_preds.setdefault(drug, []).append(
                    (
                        target_ct,
                        pred_lognorm[drug],
                        pred_lognorm[drug].shape[0],
                    )
                )
            drug_cell_preds.setdefault(
                self.control_label, []
            ).append(
                (
                    target_ct,
                    pred_lognorm["__ctrl__"],
                    pred_lognorm["__ctrl__"].shape[0],
                )
            )

            # --- Evaluate ---
            r2s, pearson_corrs = [], []
            for drug in eval_drugs:
                r2 = float(
                    r2_score(true_logfc[drug], pred_logfc[drug])
                )
                corr = float(
                    np.corrcoef(
                        true_logfc[drug], pred_logfc[drug]
                    )[0, 1]
                )
                r2s.append(r2)
                pearson_corrs.append(corr)
                log.info(
                    "  %-30s  R2=%.4f  Pearson=%.4f",
                    drug,
                    r2,
                    corr,
                )

                global_step += 1
                self._log_metrics(
                    logger,
                    self._build_metric_log_payload(
                        f"nb_cellmatch/{target_ct}",
                        {
                            drug + "/r2": r2,
                            drug + "/pearson": corr,
                        },
                    ),
                    step=global_step,
                )

            mean_r2 = float(np.mean(r2s))
            mean_pearson = float(np.mean(pearson_corrs))
            log.info(
                "  %s MEAN: R2=%.4f  Pearson=%.4f",
                target_ct,
                mean_r2,
                mean_pearson,
            )

            global_step += 1
            self._log_metrics(
                logger,
                self._build_metric_log_payload(
                    f"nb_cellmatch/{target_ct}",
                    {
                        "mean_r2": mean_r2,
                        "mean_pearson": mean_pearson,
                    },
                ),
                step=global_step,
            )

            all_results[target_ct] = {
                "mean_r2": mean_r2,
                "mean_pearson": mean_pearson,
                "per_drug_r2": dict(zip(eval_drugs, r2s)),
                "per_drug_pearson": dict(
                    zip(eval_drugs, pearson_corrs)
                ),
                "n_drugs_evaluated": len(eval_drugs),
                "n_drugs_skipped": len(skipped),
            }

        # --- Save ---
        with open(
            output_dir / "nb_cellmatch_results.pkl", "wb"
        ) as f:
            pickle.dump(all_results, f)
        log.info("Saved results to %s", output_dir)

        self._save_cell_predictions(
            drug_cell_preds,
            adata.var_names,
            output_dir / "predictions",
        )
        return all_results

    # ------------------------------------------------------------------
    # Save predictions
    # ------------------------------------------------------------------
    @staticmethod
    def _save_cell_predictions(
        drug_cell_preds: dict[
            str, list[tuple[str, np.ndarray, int]]
        ],
        var_names: Any,
        pred_dir: Path,
    ) -> None:
        """Save per-drug cell-level predictions as h5ad files."""
        import anndata as ad
        from scipy.sparse import csr_matrix

        pred_dir.mkdir(parents=True, exist_ok=True)

        for drug, entries in drug_cell_preds.items():
            arrays, obs_ct = [], []
            for ct, counts, n in entries:
                arrays.append(counts)
                obs_ct.extend([ct] * n)
            X = np.vstack(arrays)
            obs = {
                "predicted_cell_type": obs_ct,
                "sm_name": [drug] * len(obs_ct),
            }
            pred_adata = ad.AnnData(
                X=csr_matrix(X.astype(np.float32)),
                obs=obs,
                var={"gene": list(var_names)},
            )
            pred_adata.var_names = list(var_names)
            safe = drug.replace(" ", "_").replace("/", "_")
            pred_adata.write_h5ad(pred_dir / f"{safe}.h5ad")

        log.info(
            "Saved predictions for %d drugs to %s",
            len(drug_cell_preds),
            pred_dir,
        )

    # ------------------------------------------------------------------
    # Checkpoint stub
    # ------------------------------------------------------------------
    def save_checkpoint(
        self, output_dir: str | Path, **kwargs: Any
    ) -> None:
        """No-op: NB-MLP is retrained from scratch each run."""

    # ------------------------------------------------------------------
    # BaseModel abstract stubs
    # ------------------------------------------------------------------
    def forward(
        self, x: torch.Tensor, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        """Not used -- fitting is done in :meth:`fit`."""
        del kwargs
        return {"output": x, "embedding": x}

    def get_representation(
        self, x: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Not used -- fitting is done in :meth:`fit`."""
        del kwargs
        return x

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        training: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Not used -- fitting is done in :meth:`fit`."""
        del training
        return {"loss": batch.get("loss", torch.tensor(0.0))}
