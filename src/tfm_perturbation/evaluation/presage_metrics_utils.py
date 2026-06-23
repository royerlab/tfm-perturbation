# mypy: ignore-errors
from __future__ import annotations

import json
import os
from functools import cache
from typing import Iterable

import anndata
import numpy as np
import pandas as pd
import scanpy as sc

try:
    import cupy as cp  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional GPU dependency
    cp = None

from scipy.stats import median_abs_deviation, spearmanr
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)


def _require_cupy() -> None:
    if cp is None:
        raise ImportError(
            "gpu=True requires `cupy`, but it is not installed in this environment."
        )


def sphering_transform(cov, reg_param=1e-6, reg_trace=False, gpu=False, rotate=True):
    """Return a sphering (whitening) transform and its inverse for ``cov``."""
    if gpu:
        _require_cupy()
    xp = cp if gpu else np

    if reg_trace:
        cov = (1 - reg_param) * cov + reg_param * xp.trace(cov) / cov.shape[0] * xp.eye(
            cov.shape[0]
        )
    else:
        cov = cov + reg_param * xp.eye(cov.shape[0])
    s, V = xp.linalg.eigh(cov)

    D = xp.diag(1.0 / xp.sqrt(s))
    Dinv = xp.diag(xp.sqrt(s))
    W = V @ D
    Winv = Dinv @ V.T
    if rotate:
        W = W @ V.T
        Winv = V @ Winv

    return W, Winv


def empirical_covariance(X, gpu=False, ddof=1.0):
    """Return the empirical mean and covariance of ``X``."""
    if gpu:
        _require_cupy()
    xp = cp if gpu else np
    n_obs, _ = X.shape
    loc = xp.mean(X, axis=0)
    X = X - loc
    cov = (X.T @ X) / (n_obs - ddof)
    return loc, cov


def oas_covariance(X, gpu=False, ddof=1.0):
    """Return OAS-shrinkage mean and covariance of ``X``."""
    if gpu:
        _require_cupy()
    xp = cp if gpu else np
    X = xp.asarray(X)

    n_obs, n_feat = X.shape
    loc = xp.mean(X, axis=0)
    X = X - loc
    cov = (X.T @ X) / (n_obs - ddof)

    tr = xp.trace(cov)
    tr_sq = tr**2
    frob_sq = xp.sum(cov**2)

    num = (1 - 2 / n_feat) * frob_sq + tr_sq
    denom = (n_obs + 1 - 2 / n_feat) * (frob_sq - tr_sq / n_feat)
    shrinkage = 1.0 if denom == 0 else min(num / denom, 1.0)
    cov_ret = (1.0 - shrinkage) * cov + shrinkage * tr / n_feat

    return loc, cov_ret


class SpheringTransform:
    """Whitening transform fit on control samples."""

    def __init__(
        self,
        controls,
        reg_param=1e-6,
        reg_trace=False,
        rotate=True,
        gpu=False,
        oas=False,
    ):
        self.gpu = gpu

        if self.gpu:
            _require_cupy()
            controls = cp.asarray(controls)
        if oas:
            self.mu, cov = oas_covariance(controls, gpu=gpu)
        else:
            self.mu, cov = empirical_covariance(controls, gpu=gpu)
        self.W, self.Winv = sphering_transform(
            cov, reg_param=reg_param, reg_trace=reg_trace, gpu=gpu, rotate=rotate
        )

    def normalize(self, X):
        """Whiten ``X`` using the fitted transform."""
        if self.gpu:
            X = cp.asarray(X)
        ret = (X - self.mu) @ self.W
        return ret

    def recolor(self, X):
        """Invert the whitening transform applied to ``X``."""
        if self.gpu:
            X = cp.asarray(X)
        ret = X @ self.Winv + self.mu
        return ret


def run_sphering_transform(
    adata: anndata.AnnData,
    reg_param: float = 1e-3,
    reg_trace: bool = True,
    gpu: bool = False,
    oas: bool = True,
    query: str = "gene_symbol == 'NTC'",
    embedding_key: str = "X_pca",
    out_key: str = "X_pca_sphered",
) -> anndata.AnnData:
    """Fit a sphering transform on the control query and apply it to ``adata``."""
    if query is not None:
        idx = adata.obs.query(query).index
    else:
        idx = adata.index

    control_features = adata[idx, :].obsm[embedding_key]
    if gpu:
        _require_cupy()
        control_features = cp.asarray(control_features)

    normalizer = SpheringTransform(
        control_features, reg_param=reg_param, reg_trace=reg_trace, gpu=gpu, oas=oas
    )

    features = adata.obsm[embedding_key]
    if gpu:
        features = cp.asarray(features)
    features_sphered = normalizer.normalize(adata.obsm[embedding_key])
    if gpu:
        features_sphered = features_sphered.get()

    adata.obsm[out_key] = features_sphered
    return adata


def get_null_distribution_each_n(mat, covariance_matrix, ncells, unbiased, nrep=1000):
    """Return a bootstrap null distribution of energy distances per cell count."""
    temp_adatas = []
    for tup in mat.obs.groupby("gene"):
        if tup[1].shape[0] > 100:
            locs = np.random.choice(tup[1].index.values.ravel(), 100, replace=False)
            temp_adatas.append(mat[locs, :])
        else:
            temp_adatas.append(mat[tup[1].index, :])
    mat = sc.concat(temp_adatas).X

    uniq_ncells = np.unique(ncells)
    null_vecs = {}
    counter = 0
    for n in uniq_ncells:
        print(n, counter / len(uniq_ncells))
        counter += 1
        subsampled_mat = np.zeros((nrep, mat.shape[1]))
        for i in range(nrep):
            locs = np.random.choice(np.arange(mat.shape[0]), n, replace=False)
            temp_mat = mat[locs, :]
            subsampled_mat[i, :] = np.mean(temp_mat, axis=0)
        ncells = np.array([n for _ in range(nrep)])
        squared_l2_norm = compute_squared_l2_norm(
            subsampled_mat,
            covariance_matrix,
            ncells,
            unbiased=unbiased,
        )
        null_vecs[n] = squared_l2_norm
    return null_vecs


def compute_squared_l2_norm(mat, covariance_matrix, ncells, unbiased):
    """Return per-row L2 norms, optionally bias-corrected by the covariance trace."""
    biased_l2_norm = np.linalg.norm(mat, axis=1)
    if not unbiased:
        return biased_l2_norm
    trace_covariance = np.trace(covariance_matrix)
    unbiased_l2_norm_squared = biased_l2_norm**2 - (1 / ncells) * trace_covariance
    return np.sqrt(unbiased_l2_norm_squared)


def get_virtual_screen_scores(
    adata_pred: sc.AnnData,
    adata_gt: sc.AnnData,
    k: int,
    group: str,
    test_pert_names: Iterable[str],
):
    """Return top-k virtual-screen recovery scores for the test perturbations."""
    gt_scores = adata_gt.obs.loc[:, group].sort_values(ascending=False)
    pred_scores = adata_pred.obs.loc[:, group]
    pred_scores = pred_scores.loc[gt_scores.index]

    train_gt_scores = gt_scores.loc[~gt_scores.index.isin(test_pert_names)]
    gt_scores = gt_scores[test_pert_names]
    pred_scores = pred_scores[test_pert_names]
    cor = spearmanr(pred_scores.values.ravel(), gt_scores.values.ravel())
    scores = {"spearmanr": cor[0]}

    mad = median_abs_deviation(train_gt_scores)
    median_score = np.median(train_gt_scores)

    binary_vec = gt_scores > median_score + k * mad
    positive_perturbations = binary_vec[binary_vec].index.values.ravel()
    if len(np.unique(binary_vec)) != 1:
        scores["positive_auroc"] = roc_auc_score(binary_vec, pred_scores)
        scores["positive_avgp"] = average_precision_score(binary_vec, pred_scores)

    pred_scores = pred_scores.loc[gt_scores.index]
    binary_vec = gt_scores < median_score - k * mad
    negative_perturbations = binary_vec[binary_vec].index.values.ravel()
    pred_scores *= -1
    if len(np.unique(binary_vec)) != 1:
        scores["negative_auroc"] = roc_auc_score(binary_vec, pred_scores)
        scores["negative_avgp"] = average_precision_score(binary_vec, pred_scores)

    return (
        scores,
        pred_scores,
        gt_scores,
        (positive_perturbations, negative_perturbations),
    )


def resource_path(filename: str) -> str:
    """Return the absolute path to a bundled file under ``resources/``."""
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "resources", filename
    )


@cache
def load_replogle_gene_sets() -> pd.DataFrame:
    """Load the bundled Replogle gene-set markers as a DataFrame."""
    marker_path = resource_path("replogle_gene_set_markers.json")
    if not os.path.isfile(marker_path):
        return pd.DataFrame(columns=["gene_set"])
    with open(marker_path, encoding="utf-8") as f:
        gene_sets = json.load(f)
    return (
        pd.Series(
            {gene: set_id for set_id, genes in gene_sets.items() for gene in genes},
            name="gene_name",
        )
        .astype(int)
        .to_frame("gene_set")
    )
