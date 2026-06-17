#!/usr/bin/env python
"""Stratify CD4 GW benchmark results by perturbation effect size.

Tests the "weak training signal" hypothesis: most GW perturbations have
near-zero logFCs, so aggregate metrics are dominated by noise.

For each test perturbation we compute the effect size (L2 norm of logFC
across all genes), then bin perturbations into quantile groups and
recompute per-group cosine similarity and MSE for models whose predictions
can be reconstructed from data alone (mean baseline, bootstrap error).

Usage:
    python scripts/stratify_cd4_gw_by_effect_size.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.spatial.distance import cosine

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_BASE = Path("/hpc/projects/icd.fast.ops/multpert/presage/data")
SPLITS_BASE = Path("/hpc/projects/icd.fast.ops/multpert/presage/splits")

DONORS = {"d1": "cd4_gw_d1", "d2": "cd4_gw_d2"}
N_FOLDS = 5
QUANTILES = [0, 0.50, 0.75, 0.90, 1.0]  # bottom 50%, 50-75%, 75-90%, top 10%
QUANTILE_LABELS = ["bottom_50%", "50-75%", "75-90%", "top_10%"]


def load_data(dataset: str) -> sc.AnnData:
    """Load processed h5ad."""
    path = DATA_BASE / dataset / "perturb_processed.h5ad"
    return sc.read_h5ad(path)


def load_split(dataset: str, fold: int) -> dict:
    """Load train/test split."""
    path = SPLITS_BASE / f"{dataset}_random_splits" / f"seed_{fold}.json"
    with open(path) as f:
        return json.load(f)


def compute_logfc(
    adata: sc.AnnData, pert_key: str = "perturbation", ctrl_label: str = "control"
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute per-perturbation logFC (perturbation mean - control mean).

    Returns
    -------
    logfc_df : DataFrame (perturbations × genes)
    ctrl_mean : 1-d array (genes,)
    """
    ctrl_mask = adata.obs[pert_key] == ctrl_label
    ctrl_mean = np.asarray(adata[ctrl_mask].X.mean(axis=0)).ravel()

    perts = [p for p in adata.obs[pert_key].unique() if p != ctrl_label]
    logfcs = {}
    for p in perts:
        mask = adata.obs[pert_key] == p
        pert_mean = np.asarray(adata[mask].X.mean(axis=0)).ravel()
        logfcs[p] = pert_mean - ctrl_mean
    logfc_df = pd.DataFrame(logfcs, index=adata.var_names).T
    return logfc_df, ctrl_mean


def effect_size(logfc_df: pd.DataFrame) -> pd.Series:
    """L2 norm of logFC per perturbation."""
    return np.sqrt((logfc_df**2).sum(axis=1))


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity (1 - cosine distance), handles zero vectors."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(1.0 - cosine(a, b))


def stratified_metrics(
    logfc_df: pd.DataFrame,
    predictions: pd.DataFrame,
    test_perts: list[str],
    quantiles: list[float],
    labels: list[str],
) -> pd.DataFrame:
    """Compute metrics per effect-size quantile bin.

    Parameters
    ----------
    logfc_df : ground truth logFC (all perturbations × genes)
    predictions : predicted logFC (test perturbations × genes)
    test_perts : list of test perturbation names
    quantiles : quantile boundaries
    labels : bin labels

    Returns
    -------
    DataFrame with per-bin metrics
    """
    test_logfc = logfc_df.loc[test_perts]
    es = effect_size(test_logfc)
    bins = pd.qcut(es, q=quantiles, labels=labels, duplicates="drop")

    rows = []
    for label in labels:
        if label not in bins.values:
            continue
        group_perts = bins[bins == label].index.tolist()
        gt = test_logfc.loc[group_perts].values
        pred = predictions.loc[group_perts].values

        # per-perturbation metrics, then average
        cossims = [cosine_sim(gt[i], pred[i]) for i in range(len(group_perts))]
        mses = [float(np.mean((gt[i] - pred[i]) ** 2)) for i in range(len(group_perts))]
        # normalized MSE: MSE / ||gt||^2
        norm_mses = []
        for i in range(len(group_perts)):
            gt_norm = float(np.mean(gt[i] ** 2))
            norm_mses.append(mses[i] / gt_norm if gt_norm > 0 else np.nan)

        rows.append(
            {
                "bin": label,
                "n_perts": len(group_perts),
                "mean_effect_size": float(es[group_perts].mean()),
                "median_effect_size": float(es[group_perts].median()),
                "cosine_sim": float(np.mean(cossims)),
                "cosine_sim_std": float(np.std(cossims)),
                "mse": float(np.mean(mses)),
                "normalized_mse": float(np.nanmean(norm_mses)),
            }
        )
    return pd.DataFrame(rows)


def main():
    for donor_label, dataset in DONORS.items():
        print(f"\n{'=' * 80}")
        print(f"  DONOR {donor_label.upper()} ({dataset})")
        print(f"{'=' * 80}")

        adata = load_data(dataset)
        logfc_df, _ctrl_mean = compute_logfc(adata)
        es = effect_size(logfc_df)

        # Effect size distribution
        print(
            f"\nEffect size distribution (L2 norm of logFC, {len(es)} perturbations):"
        )
        print(
            f"  mean={es.mean():.4f}  std={es.std():.4f}  "
            f"median={es.median():.4f}  max={es.max():.4f}"
        )
        for q in [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]:
            print(f"  {q:.0%} percentile: {es.quantile(q):.4f}")

        # Per-fold stratified analysis
        for fold in range(N_FOLDS):
            split = load_split(dataset, fold)
            train_perts = [p for p in split["train"] if p in logfc_df.index]
            test_perts = [p for p in split["test"] if p in logfc_df.index]

            if fold == 0:
                print(
                    f"\nFold 0: {len(train_perts)} train, {len(test_perts)} test perturbations"
                )
                test_es = es[test_perts]
                print(
                    f"Test set effect size: mean={test_es.mean():.4f} "
                    f"median={test_es.median():.4f} max={test_es.max():.4f}"
                )

            # --- Mean Baseline: predict training mean for all test perts ---
            train_mean = logfc_df.loc[train_perts].mean(axis=0)
            mean_pred = pd.DataFrame(
                np.tile(train_mean.values, (len(test_perts), 1)),
                index=test_perts,
                columns=logfc_df.columns,
            )

            # --- Bootstrap Error (oracle): predict ground truth (self) ---
            # Bootstrap resamples guides and re-averages; with enough guides
            # the mean converges to the true mean. This IS the ground truth.
            bootstrap_pred = logfc_df.loc[test_perts]

            if fold == 0:
                print("\n--- Mean Baseline (stratified by effect size) ---")
                df = stratified_metrics(
                    logfc_df, mean_pred, test_perts, QUANTILES, QUANTILE_LABELS
                )
                print(df.to_string(index=False))

                print("\n--- Bootstrap Error / Oracle (stratified by effect size) ---")
                df = stratified_metrics(
                    logfc_df, bootstrap_pred, test_perts, QUANTILES, QUANTILE_LABELS
                )
                print(df.to_string(index=False))

        # Aggregate across folds for Mean Baseline
        print(f"\n--- Mean Baseline: aggregated across {N_FOLDS} folds ---")
        all_fold_results = []
        for fold in range(N_FOLDS):
            split = load_split(dataset, fold)
            train_perts = [p for p in split["train"] if p in logfc_df.index]
            test_perts = [p for p in split["test"] if p in logfc_df.index]

            train_mean = logfc_df.loc[train_perts].mean(axis=0)
            mean_pred = pd.DataFrame(
                np.tile(train_mean.values, (len(test_perts), 1)),
                index=test_perts,
                columns=logfc_df.columns,
            )
            df = stratified_metrics(
                logfc_df, mean_pred, test_perts, QUANTILES, QUANTILE_LABELS
            )
            df["fold"] = fold
            all_fold_results.append(df)

        agg = pd.concat(all_fold_results)
        summary = agg.groupby("bin").agg(
            n_perts=("n_perts", "mean"),
            mean_effect_size=("mean_effect_size", "mean"),
            cosine_sim_mean=("cosine_sim", "mean"),
            cosine_sim_std=("cosine_sim", "std"),
            normalized_mse_mean=("normalized_mse", "mean"),
            normalized_mse_std=("normalized_mse", "std"),
        )
        # Preserve quantile order
        summary = summary.reindex(QUANTILE_LABELS)
        print(summary.to_string())

        # Key question: what fraction of signal lives in top 10%?
        print("\n--- Signal concentration ---")
        for q_label, q_lo, q_hi in zip(QUANTILE_LABELS, QUANTILES[:-1], QUANTILES[1:]):
            mask = (es >= es.quantile(q_lo)) & (es <= es.quantile(q_hi))
            frac_signal = float((es[mask] ** 2).sum() / (es**2).sum())
            print(
                f"  {q_label}: {mask.sum()} perts, "
                f"{frac_signal:.1%} of total signal (sum of squared L2 norms)"
            )


if __name__ == "__main__":
    main()
