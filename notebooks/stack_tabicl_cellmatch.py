"""
Cell-level TabICL approach for cross-cell-type drug response prediction.

Zero-shot approach (like STACK): trained only on control cells.

1. Fit shared PCA on all control cells (T + target)
2. Match T ctrl → target ctrl cells (NN or OT) to create paired training rows
3. Train TabICL: PCA(T_ctrl) → PCA(target_ctrl) per PCA component
4. For each drug: project T pert cells → predict target PCA → inverse PCA → gene space
5. Compare with STACK and ground truth (pseudobulk logFC)
"""

from __future__ import annotations

import logging
import os
import time

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLRegressor

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = "/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data"
STACK_OUTPUT_DIR = f"{DATA_DIR}/tutorial-pred-output"
CONTROL_LABEL = "Dimethyl Sulfoxide"
CELL_TYPE_COL = "broad_cell_class"
DRUG_COL = "sm_name"
SOURCE_CELL_TYPE = "t cell"
TARGET_CELL_TYPES = ["myeloid leukocyte", "lymphocyte of b lineage"]

N_PCA = 50  # shared PCA components
TABICL_N_ESTIMATORS = 8


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def to_dense(X: np.ndarray | sparse.spmatrix) -> np.ndarray:
    if sparse.issparse(X):
        return X.toarray().astype(np.float32)
    return np.asarray(X, dtype=np.float32)


def pseudobulk_logfc(
    adata: ad.AnnData, cell_type: str, drug: str, ctrl_pseudo_log1p: np.ndarray
) -> np.ndarray:
    """Compute log1p(mean(raw)) - log1p(mean(raw_ctrl)) for a cell type + drug."""
    mask = (adata.obs[CELL_TYPE_COL] == cell_type) & (adata.obs[DRUG_COL] == drug)
    X = to_dense(adata[mask].X)
    return np.log1p(X.mean(axis=0)) - ctrl_pseudo_log1p


def match_nn(source_pca: np.ndarray, target_pca: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NN matching: for each target cell, find nearest source cell.

    Returns (source_indices, target_indices) of equal length.
    """
    nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
    nn.fit(source_pca)
    _, indices = nn.kneighbors(target_pca)
    src_idx = indices.ravel()
    tgt_idx = np.arange(len(target_pca))
    return src_idx, tgt_idx


def match_ot(
    source_pca: np.ndarray, target_pca: np.ndarray, max_size: int = 2000
) -> tuple[np.ndarray, np.ndarray]:
    """Optimal transport matching via linear_sum_assignment.

    Subsamples source to max_size if needed (target is usually smaller).
    Returns (source_indices, target_indices) of equal length.
    """
    n_src, n_tgt = len(source_pca), len(target_pca)

    # Subsample source if too large
    if n_src > max_size:
        rng = np.random.RandomState(42)
        src_subset = rng.choice(n_src, size=max_size, replace=False)
        source_sub = source_pca[src_subset]
    else:
        src_subset = np.arange(n_src)
        source_sub = source_pca

    # Cost matrix (euclidean)
    cost = cdist(source_sub, target_pca, metric="euclidean")
    row_ind, col_ind = linear_sum_assignment(cost)

    return src_subset[row_ind], col_ind


def run_tabicl_cell_prediction(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test_dict: dict[str, np.ndarray],
    n_pca: int = N_PCA,
    n_estimators: int = TABICL_N_ESTIMATORS,
) -> dict[str, np.ndarray]:
    """Train TabICL on matched cell pairs, predict for each drug's T cells.

    Parameters
    ----------
    X_train : (n_matched, k) source cell PCA scores
    Y_train : (n_matched, k) target cell PCA scores
    X_test_dict : {drug: (n_t_cells_drug, k)} T cells per drug in PCA space
    n_pca : number of PCA components (= k)

    Returns
    -------
    {drug: (n_t_cells_drug, k)} predicted target PCA scores per drug
    """
    # Scale features
    x_scaler = StandardScaler()
    X_train_s = x_scaler.fit_transform(X_train).astype(np.float32)

    predictions = {drug: np.zeros((Xt.shape[0], n_pca), dtype=np.float32) for drug, Xt in X_test_dict.items()}

    reg = TabICLRegressor(
        n_estimators=n_estimators,
        feat_shuffle_method="latin",
        outlier_threshold=4.0,
        device="cuda",
    )

    for comp_j in range(n_pca):
        y_j = Y_train[:, comp_j].astype(np.float32).ravel()
        reg.fit(X_train_s, y_j, kv_cache=True)

        for drug, Xt in X_test_dict.items():
            Xt_s = x_scaler.transform(Xt).astype(np.float32)
            pred = reg.predict(Xt_s)
            predictions[drug][:, comp_j] = np.asarray(pred, dtype=np.float32).ravel()

        if (comp_j + 1) % 10 == 0 or comp_j == n_pca - 1:
            log.info("  [TabICL] fitted component %d/%d", comp_j + 1, n_pca)

    return predictions


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
log.info("Loading data...")
adata = sc.read_h5ad(f"{DATA_DIR}/tutorial-pred-data/openproblems_donor1.h5ad")
log.info("Full dataset: %s", adata.shape)

drugs = sorted([d for d in adata.obs[DRUG_COL].unique() if d != CONTROL_LABEL])
log.info("Drugs (excl. control): %d — %s", len(drugs), drugs)

# Get source (T cell) subsets
t_ctrl = adata[
    (adata.obs[CELL_TYPE_COL] == SOURCE_CELL_TYPE)
    & (adata.obs[DRUG_COL] == CONTROL_LABEL)
]
log.info("T ctrl cells: %d", t_ctrl.n_obs)

# Pre-compute T cell drug subsets (raw dense)
t_drug_cells = {}
for drug in drugs:
    mask = (adata.obs[CELL_TYPE_COL] == SOURCE_CELL_TYPE) & (adata.obs[DRUG_COL] == drug)
    t_drug_cells[drug] = to_dense(adata[mask].X)
    log.info("  T cells under %-25s: %d", drug, t_drug_cells[drug].shape[0])

t_ctrl_dense = to_dense(t_ctrl.X)


# ---------------------------------------------------------------------------
# Run for each target cell type × matching method
# ---------------------------------------------------------------------------
all_results = {}

for target_ct in TARGET_CELL_TYPES:
    log.info("=" * 70)
    log.info("TARGET: %s", target_ct)
    log.info("=" * 70)

    # Target control cells
    tgt_ctrl = adata[
        (adata.obs[CELL_TYPE_COL] == target_ct)
        & (adata.obs[DRUG_COL] == CONTROL_LABEL)
    ]
    tgt_ctrl_dense = to_dense(tgt_ctrl.X)
    log.info("Target ctrl cells: %d", tgt_ctrl.n_obs)

    # Ground truth: pseudobulk logFC per drug
    ctrl_pseudo_log1p = np.log1p(tgt_ctrl_dense.mean(axis=0))
    true_logfc = {}
    for drug in drugs:
        true_logfc[drug] = pseudobulk_logfc(adata, target_ct, drug, ctrl_pseudo_log1p)

    # --- Shared PCA on control cells (T + target) ---
    combined_log1p = np.log1p(np.vstack([t_ctrl_dense, tgt_ctrl_dense]))
    pca = PCA(n_components=N_PCA)
    pca.fit(combined_log1p)
    var_explained = pca.explained_variance_ratio_.sum()
    log.info("Shared PCA: %d components, %.1f%% variance explained", N_PCA, var_explained * 100)

    # Project all cells
    t_ctrl_pca = pca.transform(np.log1p(t_ctrl_dense))
    tgt_ctrl_pca = pca.transform(np.log1p(tgt_ctrl_dense))

    # Project T cells per drug
    t_drug_pca = {}
    for drug in drugs:
        t_drug_pca[drug] = pca.transform(np.log1p(t_drug_cells[drug]))

    # --- Two matching strategies ---
    for match_name, match_fn in [("NN", match_nn), ("OT", match_ot)]:
        log.info("-" * 50)
        log.info("Matching: %s", match_name)

        t0 = time.perf_counter()
        src_idx, tgt_idx = match_fn(t_ctrl_pca, tgt_ctrl_pca)
        log.info("  Matched %d pairs in %.1fs", len(src_idx), time.perf_counter() - t0)

        X_train = t_ctrl_pca[src_idx]  # (n_pairs, k)
        Y_train = tgt_ctrl_pca[tgt_idx]  # (n_pairs, k)

        # --- TabICL prediction ---
        t0 = time.perf_counter()
        pca_preds = run_tabicl_cell_prediction(
            X_train, Y_train, t_drug_pca, n_pca=N_PCA
        )
        elapsed = time.perf_counter() - t0
        log.info("  TabICL prediction done in %.1fs", elapsed)

        # Also predict for control T cells (to get predicted ctrl pseudobulk)
        ctrl_pca_preds = run_tabicl_cell_prediction(
            X_train, Y_train, {"ctrl": t_ctrl_pca}, n_pca=N_PCA
        )["ctrl"]

        # Inverse PCA → gene space → pseudobulk → logFC
        pred_ctrl_log1p = pca.inverse_transform(ctrl_pca_preds)  # (n_t_ctrl, n_genes)
        pred_ctrl_pseudo = np.expm1(pred_ctrl_log1p).clip(min=0).mean(axis=0)
        pred_ctrl_pseudo_log1p = np.log1p(pred_ctrl_pseudo)

        pred_logfc = {}
        for drug in drugs:
            pred_drug_log1p = pca.inverse_transform(pca_preds[drug])
            pred_drug_pseudo = np.expm1(pred_drug_log1p).clip(min=0).mean(axis=0)
            pred_logfc[drug] = np.log1p(pred_drug_pseudo) - pred_ctrl_pseudo_log1p

        # --- Evaluate ---
        log.info("  --- %s | %s ---", target_ct, match_name)
        r2s, corrs = [], []
        for drug in drugs:
            y_true = true_logfc[drug]
            y_pred = pred_logfc[drug]
            r2 = r2_score(y_true, y_pred)
            corr = np.corrcoef(y_true, y_pred)[0, 1]
            r2s.append(r2)
            corrs.append(corr)
            log.info("    %-30s  R²=%.4f  Pearson=%.4f", drug, r2, corr)

        mean_r2, mean_corr = np.mean(r2s), np.mean(corrs)
        log.info("    MEAN:  R²=%.4f  Pearson=%.4f", mean_r2, mean_corr)
        all_results[(target_ct, match_name)] = {"r2": mean_r2, "corr": mean_corr, "per_drug_r2": dict(zip(drugs, r2s)), "per_drug_corr": dict(zip(drugs, corrs))}


# ---------------------------------------------------------------------------
# STACK evaluation (same as before)
# ---------------------------------------------------------------------------
log.info("=" * 70)
log.info("STACK vs ground truth")
log.info("=" * 70)

stack_ctrl_path = os.path.join(STACK_OUTPUT_DIR, "Dimethyl_Sulfoxide.h5ad")
if os.path.exists(stack_ctrl_path):
    stack_ctrl = sc.read_h5ad(stack_ctrl_path)

    for target_ct in TARGET_CELL_TYPES:
        log.info("--- %s ---", target_ct)

        # True control pseudobulk
        tgt_ctrl_mask = (adata.obs[CELL_TYPE_COL] == target_ct) & (adata.obs[DRUG_COL] == CONTROL_LABEL)
        ctrl_pseudo_log1p = np.log1p(to_dense(adata[tgt_ctrl_mask].X).mean(axis=0))

        # STACK control pseudobulk
        ct_mask_ctrl = stack_ctrl.obs[CELL_TYPE_COL] == target_ct
        stack_ctrl_pseudo_log1p = np.log1p(to_dense(stack_ctrl[ct_mask_ctrl].X).mean(axis=0))

        stack_gene_list = stack_ctrl.var_names.tolist()
        our_genes = adata.var_names.tolist()
        # Gene alignment
        common = [g for g in our_genes if g in stack_gene_list]
        our_idx = [our_genes.index(g) for g in common]
        stack_idx = [stack_gene_list.index(g) for g in common]

        r2s, corrs = [], []
        for drug in drugs:
            safe_drug = drug.replace(" ", "_")
            drug_path = os.path.join(STACK_OUTPUT_DIR, f"{safe_drug}.h5ad")
            if not os.path.exists(drug_path):
                continue
            stack_drug = sc.read_h5ad(drug_path)
            ct_mask = stack_drug.obs[CELL_TYPE_COL] == target_ct
            stack_drug_pseudo_log1p = np.log1p(to_dense(stack_drug[ct_mask].X).mean(axis=0))
            stack_logfc = stack_drug_pseudo_log1p[stack_idx] - stack_ctrl_pseudo_log1p[stack_idx]

            # True logFC on common genes
            tgt_drug_mask = (adata.obs[CELL_TYPE_COL] == target_ct) & (adata.obs[DRUG_COL] == drug)
            true_drug_pseudo_log1p = np.log1p(to_dense(adata[tgt_drug_mask].X).mean(axis=0))
            true_lfc = (true_drug_pseudo_log1p - ctrl_pseudo_log1p)[our_idx]

            r2 = r2_score(true_lfc, stack_logfc)
            corr = np.corrcoef(true_lfc, stack_logfc)[0, 1]
            r2s.append(r2)
            corrs.append(corr)
            log.info("  %-30s  R²=%.4f  Pearson=%.4f", drug, r2, corr)

        log.info("  MEAN:  R²=%.4f  Pearson=%.4f", np.mean(r2s), np.mean(corrs))
        all_results[(target_ct, "STACK")] = {"r2": np.mean(r2s), "corr": np.mean(corrs)}

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
log.info("=" * 70)
log.info("SUMMARY")
log.info("=" * 70)
log.info("%-25s %-8s %10s %12s", "Cell Type", "Method", "Mean R²", "Mean Pearson")
log.info("-" * 60)
for (ct, method), res in sorted(all_results.items()):
    ct_short = "myeloid" if "myeloid" in ct else "B cell"
    log.info("%-25s %-8s %10.4f %12.4f", ct_short, method, res["r2"], res["corr"])

log.info("Done.")
