"""
TabICL-frozen approach to cross-cell-type drug response prediction.

Replicates the STACK tutorial task: given T cell drug responses, predict
myeloid/B cell gene expression under the same drugs.

Approach:
  - X (modality 1): PCA(T_cell_logFC) per drug — the T cell response IS the
    perturbation "embedding" (a biologically-measured drug fingerprint)
  - Y target: PCA(myeloid_logFC) or PCA(B_cell_logFC) per drug
  - Evaluation: leave-one-out on 14 drugs
  - Inverse PCA back to gene space, compare with STACK output & ground truth
"""

from __future__ import annotations

import logging
import os
import time

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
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
SOURCE_CELL_TYPE = "t cell"  # context (what STACK uses)
TARGET_CELL_TYPES = ["myeloid leukocyte", "lymphocyte of b lineage"]

# PCA dims — capped by n_drugs-1 in LOO (max 13)
Y_PCA_N_COMPONENTS = 12  # target gene space
X_PCA_N_COMPONENTS = 12  # source cell logFC space

# TabICL settings
TABICL_N_ESTIMATORS = 8


# ---------------------------------------------------------------------------
# 1. Load data & compute pseudobulk logFC
# ---------------------------------------------------------------------------
def compute_pseudobulk_logfc(
    adata: ad.AnnData,
    cell_type: str,
    control_label: str = CONTROL_LABEL,
) -> pd.DataFrame:
    """Compute mean logFC vs control for each drug, for a given cell type.

    Returns DataFrame: rows = drugs (excl. control), cols = genes.
    """
    mask = adata.obs[CELL_TYPE_COL] == cell_type
    sub = adata[mask]

    # Pseudobulk per drug
    drugs = sub.obs[DRUG_COL].unique().tolist()
    pseudobulk = {}
    for drug in drugs:
        cells = sub[sub.obs[DRUG_COL] == drug]
        X = cells.X
        if sparse.issparse(X):
            X = X.toarray()
        pseudobulk[drug] = np.mean(X, axis=0).ravel()

    # Log1p-normalise pseudobulk, then compute logFC vs control
    ctrl = np.log1p(pseudobulk[control_label])
    rows = {}
    for drug, pb in pseudobulk.items():
        if drug == control_label:
            continue
        rows[drug] = np.log1p(pb) - ctrl  # logFC

    return pd.DataFrame(rows, index=adata.var_names).T  # (n_drugs, n_genes)


log.info("Loading data...")
adata = sc.read_h5ad(f"{DATA_DIR}/tutorial-pred-data/openproblems_donor1.h5ad")
log.info("Full dataset: %s", adata.shape)

# Compute logFC for source and each target
log.info("Computing pseudobulk logFC for source (%s)...", SOURCE_CELL_TYPE)
source_logfc = compute_pseudobulk_logfc(adata, SOURCE_CELL_TYPE)
log.info("Source logFC shape: %s", source_logfc.shape)

target_logfcs = {}
for ct in TARGET_CELL_TYPES:
    log.info("Computing pseudobulk logFC for target (%s)...", ct)
    target_logfcs[ct] = compute_pseudobulk_logfc(adata, ct)
    log.info("Target logFC shape: %s", target_logfcs[ct].shape)

# Align drug order
drugs = sorted(source_logfc.index.tolist())
log.info("Drugs for prediction: %s", drugs)
assert len(drugs) == 14, f"Expected 14 drugs, got {len(drugs)}"


# ---------------------------------------------------------------------------
# 2. TabICL leave-one-out prediction
# ---------------------------------------------------------------------------
def tabicl_loo_predict(
    X_all: np.ndarray,
    Y_all: np.ndarray,
    drug_labels: list[str],
    x_pca_n: int = X_PCA_N_COMPONENTS,
    y_pca_n: int = Y_PCA_N_COMPONENTS,
    n_estimators: int = TABICL_N_ESTIMATORS,
) -> dict[str, np.ndarray]:
    """Leave-one-out prediction using TabICL frozen regressor.

    Parameters
    ----------
    X_all : (n_drugs, n_genes_source) source cell logFC
    Y_all : (n_drugs, n_genes_target) target cell logFC
    drug_labels : drug names in same order as rows
    x_pca_n, y_pca_n : PCA dimensions
    n_estimators : TabICL ensemble size

    Returns
    -------
    dict[drug_name → predicted_gene_logFC]
    """
    n_drugs = len(drug_labels)
    predictions = {}

    for loo_idx in range(n_drugs):
        drug_name = drug_labels[loo_idx]
        train_idx = [i for i in range(n_drugs) if i != loo_idx]

        X_train = X_all[train_idx]
        Y_train = Y_all[train_idx]
        X_test = X_all[[loo_idx]]

        # Cap PCA components at n_train - 1
        n_train = len(train_idx)
        x_eff = min(x_pca_n, n_train - 1, X_train.shape[1])
        y_eff = min(y_pca_n, n_train - 1, Y_train.shape[1])

        # Scale
        x_scaler = StandardScaler()
        y_scaler = StandardScaler()
        X_train_s = x_scaler.fit_transform(X_train)
        Y_train_s = y_scaler.fit_transform(Y_train)
        X_test_s = x_scaler.transform(X_test)

        # PCA
        x_pca = PCA(n_components=x_eff)
        y_pca = PCA(n_components=y_eff)
        X_train_pca = x_pca.fit_transform(X_train_s).astype(np.float32)
        Y_train_pca = y_pca.fit_transform(Y_train_s).astype(np.float32)
        X_test_pca = x_pca.transform(X_test_s).astype(np.float32)

        # TabICL: one regressor per Y component
        reg = TabICLRegressor(
            n_estimators=n_estimators,
            feat_shuffle_method="latin",
            outlier_threshold=4.0,
            device="cuda",
        )
        Y_pred_pca = np.zeros((1, y_eff), dtype=np.float32)

        for comp_idx in range(y_eff):
            reg.fit(X_train_pca, Y_train_pca[:, comp_idx].ravel(), kv_cache=True)
            pred = reg.predict(X_test_pca)
            Y_pred_pca[:, comp_idx] = np.asarray(pred, dtype=np.float32).ravel()

        # Inverse PCA → gene space
        Y_pred_scaled = y_pca.inverse_transform(Y_pred_pca)
        Y_pred = y_scaler.inverse_transform(Y_pred_scaled)
        predictions[drug_name] = Y_pred.ravel()

        log.info(
            "[LOO %d/%d] drug=%s  x_pca=%d  y_pca=%d  done",
            loo_idx + 1,
            n_drugs,
            drug_name,
            x_eff,
            y_eff,
        )

    return predictions


# ---------------------------------------------------------------------------
# 3. Run predictions for each target cell type
# ---------------------------------------------------------------------------
results = {}
for target_ct in TARGET_CELL_TYPES:
    log.info("=" * 60)
    log.info("Predicting for: %s", target_ct)
    log.info("=" * 60)

    # Align genes between source and target
    common_genes = source_logfc.columns.intersection(target_logfcs[target_ct].columns)
    X_all = source_logfc.loc[drugs, common_genes].values.astype(np.float32)
    Y_all = target_logfcs[target_ct].loc[drugs, common_genes].values.astype(np.float32)

    t0 = time.perf_counter()
    preds = tabicl_loo_predict(X_all, Y_all, drugs)
    elapsed = time.perf_counter() - t0
    log.info("Elapsed: %.1f seconds", elapsed)

    results[target_ct] = {
        "predictions": preds,
        "true_values": {d: Y_all[i] for i, d in enumerate(drugs)},
        "genes": common_genes.tolist(),
    }


# ---------------------------------------------------------------------------
# 4. Evaluate: compare TabICL vs ground truth
# ---------------------------------------------------------------------------
log.info("=" * 60)
log.info("EVALUATION: TabICL LOO vs ground truth")
log.info("=" * 60)

for target_ct in TARGET_CELL_TYPES:
    log.info("--- %s ---", target_ct)
    preds = results[target_ct]["predictions"]
    truths = results[target_ct]["true_values"]

    r2_per_drug = {}
    corr_per_drug = {}
    for drug in drugs:
        y_true = truths[drug]
        y_pred = preds[drug]
        r2 = r2_score(y_true, y_pred)
        corr = np.corrcoef(y_true, y_pred)[0, 1]
        r2_per_drug[drug] = r2
        corr_per_drug[drug] = corr
        log.info("  %-30s  R²=%.4f  Pearson=%.4f", drug, r2, corr)

    log.info(
        "  MEAN:  R²=%.4f  Pearson=%.4f",
        np.mean(list(r2_per_drug.values())),
        np.mean(list(corr_per_drug.values())),
    )


# ---------------------------------------------------------------------------
# 5. Compare with STACK predictions
# ---------------------------------------------------------------------------
log.info("=" * 60)
log.info("EVALUATION: STACK vs ground truth")
log.info("=" * 60)

# Load STACK control prediction for differential expression
stack_ctrl_path = os.path.join(STACK_OUTPUT_DIR, "Dimethyl_Sulfoxide.h5ad")
if os.path.exists(stack_ctrl_path):
    stack_ctrl = sc.read_h5ad(stack_ctrl_path)

    for target_ct in TARGET_CELL_TYPES:
        log.info("--- %s ---", target_ct)
        genes = results[target_ct]["genes"]
        truths = results[target_ct]["true_values"]

        # STACK predictions: compute pseudobulk logFC per drug vs STACK control
        # Filter to target cell type in STACK output
        ct_mask_ctrl = stack_ctrl.obs[CELL_TYPE_COL] == target_ct
        ctrl_X = stack_ctrl[ct_mask_ctrl].X
        if sparse.issparse(ctrl_X):
            ctrl_X = ctrl_X.toarray()
        ctrl_pseudo = np.log1p(np.mean(ctrl_X, axis=0).ravel())

        # Map STACK gene names to our gene set
        stack_gene_list = stack_ctrl.var_names.tolist()

        for drug in drugs:
            safe_drug = drug.replace(" ", "_")
            drug_path = os.path.join(STACK_OUTPUT_DIR, f"{safe_drug}.h5ad")
            if not os.path.exists(drug_path):
                log.warning("  STACK output missing for %s", drug)
                continue

            stack_drug = sc.read_h5ad(drug_path)
            ct_mask = stack_drug.obs[CELL_TYPE_COL] == target_ct
            drug_X = stack_drug[ct_mask].X
            if sparse.issparse(drug_X):
                drug_X = drug_X.toarray()
            drug_pseudo = np.log1p(np.mean(drug_X, axis=0).ravel())
            stack_logfc = drug_pseudo - ctrl_pseudo

            # Align to our gene set
            gene_idx_map = {g: i for i, g in enumerate(stack_gene_list)}
            aligned_mask = [g in gene_idx_map for g in genes]
            stack_genes_idx = [gene_idx_map[g] for g in genes if g in gene_idx_map]

            y_true = truths[drug][[i for i, m in enumerate(aligned_mask) if m]]
            y_pred_stack = stack_logfc[stack_genes_idx]

            r2 = r2_score(y_true, y_pred_stack)
            corr = np.corrcoef(y_true, y_pred_stack)[0, 1]
            log.info("  %-30s  R²=%.4f  Pearson=%.4f", drug, r2, corr)
else:
    log.warning("STACK output not found at %s", stack_ctrl_path)

log.info("Done.")
