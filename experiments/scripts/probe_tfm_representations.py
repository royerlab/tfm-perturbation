"""Q3 interpretability: linear-probe TFM representations for perturbation prediction.

Entry point mirrors ``train.py`` and reads the same ``tabpfn_multiview_*`` /
``tabicl_multiview_*`` Hydra configs (so we share data loading, PCA dims,
modality set, and split logic with the training baselines).

For each (model, dataset, fold):

1. Rebuild train/val/test X features: per-modality PCA + concat (matches
   ``concat_modality_features=true`` baselines).
2. Build Y PCA on training logFC gene matrix; project val/test.
3. Extract TFM representations per split:
   - TabPFN: fit ``TabPFNRegressor`` once on ``(x_train_pca, y_train_pca[:, 0])``
     and call ``get_embeddings(...)`` → 192-d hidden rep per perturbation.
   - TabICL: has no embedding API → fit ``TabICLRegressor`` per component for
     the first ``K`` y-PCs (K=32) and use the predicted ``mean_pca[:, :K]``
     vectors as the "TFM prediction rep" per val/test perturbation.
4. Run 4 linear probe tasks on each representation:
   - P1: regress y_true_pca[:, :20]       → mean per-component R²
   - P2: regress y_true_gene[:, top20_de] → mean per-gene R²
   - P3: classify phenocopy cluster (KMeans on TRAIN y_true_pca, k=10, nearest
         centroid labels for val/test)    → balanced accuracy
   - P4: classify DE-direction sign (sign of mean on top-20 DE genes) → AUROC

See ``experiments/research_log_interp_q3_probing.md`` for the full plan.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import time
from pathlib import Path
from typing import Any, Mapping

import hydra
import numpy as np
import pytorch_lightning as pl
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from pfn_perturbation.evaluation import compute_or_load_presage_degs
from pfn_perturbation.models.transcriptomics.tabicl_multiview import (
    _build_pickle_modality_table,
    _build_rna_logfc_adata,
    _normalize_labels,
)
from pfn_perturbation.utils import load_split_json, normalize_perturbation_label

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Feature construction
# --------------------------------------------------------------------------- #


def _build_split_labels(
    fold_splits: Mapping[str, list[str]],
    control_label: str,
    gene_index: Mapping[str, int],
) -> dict[str, list[str]]:
    """Return normalized, gene-matched labels per split (train/val/test)."""
    gene_set = set(gene_index.keys())
    out: dict[str, list[str]] = {}
    for sn in ("train", "val", "test"):
        norm = _normalize_labels(list(fold_splits[sn]), control_label)
        out[sn] = sorted({p for p in norm if p in gene_set})
    return out


def _build_concat_x_pca(
    modality_pickle_paths: Mapping[str, str],
    split_labels: Mapping[str, list[str]],
    control_label: str,
    x_pca_n_components: int,
    scale_representation: bool,
) -> dict[str, np.ndarray]:
    """Mirror ``_fit_concatenated``'s X-side feature construction.

    Per-modality scale → PCA fit on train; transform val/test; concat across
    modalities with zero-imputation for missing perturbations.

    Returns a mapping with ``x_train``, ``x_val``, ``x_test`` as
    (n_samples, sum_of_ranks) dense arrays.
    """
    train_labels = split_labels["train"]
    val_labels = split_labels["val"]
    test_labels = split_labels["test"]
    mod_names = sorted(modality_pickle_paths.keys())

    x_parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for mod_name in mod_names:
        pkl_path = modality_pickle_paths[mod_name]
        try:
            feature_map = _build_pickle_modality_table(
                pkl_path=pkl_path, control_label=control_label
            )
        except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
            log.warning("Skipping modality '%s': %s", mod_name, exc)
            continue

        avail = set(feature_map.keys())
        avail_train = [p for p in train_labels if p in avail]
        if not avail_train:
            log.warning(
                "Modality '%s' has no overlap with train labels — skipped.", mod_name
            )
            continue

        x_train_mod = np.vstack([feature_map[p] for p in avail_train]).astype(
            np.float32
        )
        scaler = StandardScaler() if scale_representation else None
        x_train_fit = (
            scaler.fit_transform(x_train_mod) if scaler is not None else x_train_mod
        )
        rank = min(x_pca_n_components, x_train_fit.shape[0], x_train_fit.shape[1])
        pca = PCA(n_components=rank)
        x_train_red = pca.fit_transform(x_train_fit)

        def _transform_split(
            labels: list[str],
            *,
            rank=rank,
            avail=avail,
            feature_map=feature_map,
            scaler=scaler,
            pca=pca,
        ) -> np.ndarray:
            out = np.zeros((len(labels), rank), dtype=np.float32)
            avail_labels = [p for p in labels if p in avail]
            avail_set = set(avail_labels)
            if not avail_labels:
                return out
            x_raw = np.vstack([feature_map[p] for p in avail_labels]).astype(np.float32)
            x_scaled = scaler.transform(x_raw) if scaler is not None else x_raw
            x_red = pca.transform(x_scaled).astype(np.float32)
            di = 0
            for ri, p in enumerate(labels):
                if p in avail_set:
                    out[ri] = x_red[di]
                    di += 1
            return out

        # For train, need to place avail_train features into the full train_labels matrix
        x_train_full = np.zeros((len(train_labels), rank), dtype=np.float32)
        avail_train_set = set(avail_train)
        di = 0
        for ri, p in enumerate(train_labels):
            if p in avail_train_set:
                x_train_full[ri] = x_train_red[di]
                di += 1
        x_parts["train"].append(x_train_full)
        x_parts["val"].append(_transform_split(val_labels))
        x_parts["test"].append(_transform_split(test_labels))
        log.info(
            "[probe] modality '%s': feature_dim=%d rank=%d train_avail=%d/%d",
            mod_name,
            x_train_mod.shape[1],
            rank,
            len(avail_train),
            len(train_labels),
        )

    if not x_parts["train"]:
        raise ValueError("No usable modalities — cannot build x_pca features.")
    return {
        "x_train": np.hstack(x_parts["train"]).astype(np.float32),
        "x_val": np.hstack(x_parts["val"]).astype(np.float32),
        "x_test": np.hstack(x_parts["test"]).astype(np.float32),
    }


# --------------------------------------------------------------------------- #
# TFM representation extraction
# --------------------------------------------------------------------------- #


def _detect_model_backend(cfg_model_target: str) -> str:
    """Return 'tabpfn' or 'tabicl' based on the Hydra model target path."""
    t = cfg_model_target.lower()
    if "tabpfn" in t:
        return "tabpfn"
    if "tabicl" in t:
        return "tabicl"
    raise ValueError(f"Unsupported model target for probing: {cfg_model_target}")


def _extract_tabpfn_embeddings(
    x_train_pca: np.ndarray,
    y_train_pca: np.ndarray,
    x_splits: Mapping[str, np.ndarray],
    n_components: int,
    n_cv_folds: int,
    tabpfn_kwargs: Mapping[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Extract TabPFN hidden embeddings aggregated over top-K y PCs.

    Two asymmetric extraction paths to avoid context-token leakage:

    * **train embeddings (leak-free via K-fold)**: for each y-PC k = 0..K-1 and
      each of ``n_cv_folds`` CV folds, fit TabPFN on the *other* folds and call
      ``get_embeddings(fold_j_rows, data_source='test')``. Each train row ends
      up embedded from a fit where it was NOT in the context. Across the K
      y-PCs these embeddings are averaged to a single 192-d vector per train
      row.
    * **val/test embeddings (no leakage possible)**: val/test are held out of
      the training context by construction. For each y-PC fit TabPFN on the
      full train set, embed val/test via ``data_source='test'``, and average
      across K.

    ``data_source='train'`` returns CONTEXT-token embeddings which live in a
    different vector space than query tokens (R² ≈ -13 on smoke runs). We
    always use ``data_source='test'`` so all three splits land in the same
    vector space.

    Also collects per-fit predictions for val/test as a side product
    (``mean_pca`` rep, the K-dim TFM prediction vector per held-out sample).
    """
    from sklearn.model_selection import KFold
    from tabpfn import TabPFNRegressor

    K = min(int(n_components), y_train_pca.shape[1])
    reg_kwargs = dict(tabpfn_kwargs)
    reg_kwargs.setdefault("fit_mode", "fit_preprocessors")

    n_train = x_train_pca.shape[0]
    n_val = x_splits["val"].shape[0]
    n_test = x_splits["test"].shape[0]

    # Embedding dim discovered from first fit
    train_emb_sum: np.ndarray | None = None
    val_emb_sum: np.ndarray | None = None
    test_emb_sum: np.ndarray | None = None
    val_pred = np.zeros((n_val, K), dtype=np.float32)
    test_pred = np.zeros((n_test, K), dtype=np.float32)

    kf = KFold(n_splits=int(n_cv_folds), shuffle=True, random_state=42)
    train_fold_indices = [(tr, te) for tr, te in kf.split(np.arange(n_train))]

    log.info(
        "[probe] TabPFN: top-%d y PCs × %d-fold CV = %d train-embed fits + %d val/test-embed fits",
        K,
        n_cv_folds,
        K * n_cv_folds,
        K,
    )
    t0 = time.perf_counter()
    n_train_fits = 0
    for k in range(K):
        y_pc = y_train_pca[:, k].ravel()

        # Leak-free train embeddings via CV
        for _fold_idx, (cv_tr, cv_te) in enumerate(train_fold_indices):
            reg = TabPFNRegressor(**reg_kwargs)
            reg.fit(x_train_pca[cv_tr], y_pc[cv_tr])
            emb = np.asarray(
                reg.get_embeddings(x_train_pca[cv_te], data_source="test"),
                dtype=np.float32,
            ).mean(axis=0)
            if train_emb_sum is None:
                train_emb_sum = np.zeros((n_train, emb.shape[1]), dtype=np.float32)
            train_emb_sum[cv_te] += emb
            n_train_fits += 1

        # Val/test embeddings + predictions from fit on full train
        reg_full = TabPFNRegressor(**reg_kwargs)
        reg_full.fit(x_train_pca, y_pc)
        if n_val > 0:
            emb_v = np.asarray(
                reg_full.get_embeddings(x_splits["val"], data_source="test"),
                dtype=np.float32,
            ).mean(axis=0)
            if val_emb_sum is None:
                val_emb_sum = np.zeros_like(emb_v)
            val_emb_sum = val_emb_sum + emb_v
            val_pred[:, k] = np.asarray(
                reg_full.predict(x_splits["val"], output_type="mean"), dtype=np.float32
            ).reshape(-1)
        if n_test > 0:
            emb_t = np.asarray(
                reg_full.get_embeddings(x_splits["test"], data_source="test"),
                dtype=np.float32,
            ).mean(axis=0)
            if test_emb_sum is None:
                test_emb_sum = np.zeros_like(emb_t)
            test_emb_sum = test_emb_sum + emb_t
            test_pred[:, k] = np.asarray(
                reg_full.predict(x_splits["test"], output_type="mean"), dtype=np.float32
            ).reshape(-1)
        if (k + 1) % 5 == 0 or (k + 1) == K:
            log.info(
                "[probe] TabPFN fit %d/%d y-PCs (elapsed=%.1fs, train-embed fits so far=%d)",
                k + 1,
                K,
                time.perf_counter() - t0,
                n_train_fits,
            )

    hidden_out: dict[str, np.ndarray] = {}
    if train_emb_sum is not None:
        # each train row was embedded K times (one per y-PC), summed into train_emb_sum
        hidden_out["train"] = (train_emb_sum / float(K)).astype(np.float32)
    else:
        hidden_out["train"] = np.zeros((0, 0), dtype=np.float32)
    hidden_out["val"] = (
        (val_emb_sum / float(K)).astype(np.float32)
        if val_emb_sum is not None
        else np.zeros((0, 0), dtype=np.float32)
    )
    hidden_out["test"] = (
        (test_emb_sum / float(K)).astype(np.float32)
        if test_emb_sum is not None
        else np.zeros((0, 0), dtype=np.float32)
    )

    pred_out: dict[str, np.ndarray] = {
        # TFM prediction on train is trivially the fit target → undefined for probe
        "train": np.zeros((0, K), dtype=np.float32),
        "val": val_pred,
        "test": test_pred,
    }
    log.info(
        "[probe] TabPFN hidden_emb (leak-free via %d-fold) K=%d: train=%s val=%s test=%s",
        n_cv_folds,
        K,
        hidden_out["train"].shape,
        hidden_out["val"].shape,
        hidden_out["test"].shape,
    )
    return hidden_out, pred_out


def _extract_tabicl_predictions(
    x_train_pca: np.ndarray,
    y_train_pca: np.ndarray,
    x_splits: Mapping[str, np.ndarray],
    n_components: int,
    tabicl_kwargs: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Fit TabICL per-component for top-K components; collect predictions.

    Returns val/test predicted-PC vectors (the TFM "prediction as representation").
    Train is **not** populated (TabICL doesn't expose in-context representations
    for train tokens separately from predictions).
    """
    from tabicl import TabICLRegressor

    K = min(int(n_components), y_train_pca.shape[1])
    reg_kwargs = dict(tabicl_kwargs)
    reg = TabICLRegressor(**reg_kwargs)

    val_pred = np.zeros((x_splits["val"].shape[0], K), dtype=np.float32)
    test_pred = np.zeros((x_splits["test"].shape[0], K), dtype=np.float32)

    log.info("[probe] TabICL: fitting %d y-PCs for prediction extraction", K)
    t0 = time.perf_counter()
    for k in range(K):
        reg.fit(x_train_pca, y_train_pca[:, k].ravel(), kv_cache=True)
        if val_pred.shape[0] > 0:
            val_pred[:, k] = np.asarray(
                reg.predict(x_splits["val"], output_type="mean"), dtype=np.float32
            ).reshape(-1)
        if test_pred.shape[0] > 0:
            test_pred[:, k] = np.asarray(
                reg.predict(x_splits["test"], output_type="mean"), dtype=np.float32
            ).reshape(-1)
        if (k + 1) % 10 == 0 or (k + 1) == K:
            log.info(
                "[probe] TabICL fit/predict %d/%d (elapsed=%.1fs)",
                k + 1,
                K,
                time.perf_counter() - t0,
            )

    return {"val": val_pred, "test": test_pred}


# --------------------------------------------------------------------------- #
# Probe targets
# --------------------------------------------------------------------------- #


def _top_de_gene_indices(
    degs: Mapping[str, list[str]],
    gene_names: list[str],
    train_labels: list[str],
    top_k: int,
) -> np.ndarray:
    """Aggregate top-K absolute-ranked DE genes across train perturbations.

    PRESAGE's ``compute_or_load_presage_degs`` returns a ranked list of gene
    names per perturbation (sorted by ``rankby_abs=True``). We count
    occurrences of each gene in the top-K of each train perturbation and keep
    the 2*K most-frequently-called genes as a compact "global DE panel."
    """
    name_to_idx = {n: i for i, n in enumerate(gene_names)}
    counts: dict[int, int] = {}
    for p in train_labels:
        info = degs.get(p)
        if not info:
            continue
        for g in info[:top_k]:
            idx = name_to_idx.get(str(g))
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
    if not counts:
        raise ValueError("No DE gene matches found for top_de selection.")
    sorted_idx = sorted(counts.keys(), key=lambda i: -counts[i])[: 2 * top_k]
    return np.asarray(sorted_idx, dtype=np.int64)


def _phenocopy_cluster_labels(
    y_train_pca: np.ndarray,
    y_split_pca: np.ndarray,
    k: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """K-means on train y_pca → nearest-centroid labels for a query split."""
    n_cluster = max(2, min(k, y_train_pca.shape[0] - 1))
    km = KMeans(n_clusters=n_cluster, n_init=10, random_state=random_state)
    train_labels = km.fit_predict(y_train_pca)
    if y_split_pca.shape[0] == 0:
        return train_labels, np.zeros(0, dtype=np.int64)
    # nearest centroid
    dists = np.linalg.norm(
        y_split_pca[:, None, :] - km.cluster_centers_[None, :, :], axis=-1
    )
    split_labels = np.argmin(dists, axis=1).astype(np.int64)
    return train_labels.astype(np.int64), split_labels


# --------------------------------------------------------------------------- #
# Probing
# --------------------------------------------------------------------------- #


def _standardize_fit(
    X: np.ndarray, fit_scaler: StandardScaler | None = None
) -> tuple[np.ndarray, StandardScaler]:
    if fit_scaler is None:
        fit_scaler = StandardScaler()
        Xs = fit_scaler.fit_transform(X)
    else:
        Xs = fit_scaler.transform(X)
    return Xs.astype(np.float32), fit_scaler


def _probe_regression(
    rep_train: np.ndarray,
    rep_eval: np.ndarray,
    y_train: np.ndarray,
    y_eval: np.ndarray,
    alpha: float = 1.0,
) -> dict[str, float]:
    """Ridge linear probe; returns mean R² and per-dim R² vector."""
    if rep_train.shape[0] == 0 or rep_eval.shape[0] == 0:
        return {"mean_r2": float("nan"), "n_train": int(rep_train.shape[0])}
    Xs, sc = _standardize_fit(rep_train)
    Xs_eval, _ = _standardize_fit(rep_eval, fit_scaler=sc)
    model = Ridge(alpha=alpha)
    model.fit(Xs, y_train)
    pred = model.predict(Xs_eval)
    r2 = (
        r2_score(y_eval, pred, multioutput="raw_values")
        if y_eval.ndim > 1
        else np.array([r2_score(y_eval, pred)])
    )
    return {
        "mean_r2": float(np.mean(r2)),
        "per_dim_r2": r2.tolist(),
        "n_train": int(rep_train.shape[0]),
        "n_eval": int(rep_eval.shape[0]),
    }


def _probe_classification(
    rep_train: np.ndarray,
    rep_eval: np.ndarray,
    y_train: np.ndarray,
    y_eval: np.ndarray,
    multiclass: bool,
    C: float = 1.0,
) -> dict[str, float]:
    """LogReg probe; multiclass → balanced accuracy, binary → AUROC."""
    if rep_train.shape[0] == 0 or rep_eval.shape[0] == 0:
        return {"n_train": int(rep_train.shape[0]), "n_eval": int(rep_eval.shape[0])}
    unique_train = np.unique(y_train)
    if unique_train.size < 2:
        log.warning(
            "[probe] only one class in y_train — skipping classification probe."
        )
        return {"n_train": int(rep_train.shape[0]), "skip": 1}
    Xs, sc = _standardize_fit(rep_train)
    Xs_eval, _ = _standardize_fit(rep_eval, fit_scaler=sc)
    if multiclass:
        model = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
        model.fit(Xs, y_train)
        pred = model.predict(Xs_eval)
        return {
            "balanced_accuracy": float(balanced_accuracy_score(y_eval, pred)),
            "n_train": int(rep_train.shape[0]),
            "n_eval": int(rep_eval.shape[0]),
            "n_classes": int(unique_train.size),
        }
    # binary
    model = LogisticRegression(C=C, max_iter=2000)
    model.fit(Xs, y_train)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(Xs_eval)
    else:
        scores = model.predict_proba(Xs_eval)[:, 1]
    unique_eval = np.unique(y_eval)
    if unique_eval.size < 2:
        return {
            "auroc": float("nan"),
            "n_train": int(rep_train.shape[0]),
            "n_eval": int(rep_eval.shape[0]),
            "skip_reason": "eval has <2 classes",
        }
    return {
        "auroc": float(roc_auc_score(y_eval, scores)),
        "n_train": int(rep_train.shape[0]),
        "n_eval": int(rep_eval.shape[0]),
    }


def _run_all_probes(
    reps: Mapping[str, dict[str, np.ndarray]],
    y_train_pca: np.ndarray,
    y_val_pca: np.ndarray,
    y_test_pca: np.ndarray,
    y_train_genes: np.ndarray,
    y_val_genes: np.ndarray,
    y_test_genes: np.ndarray,
    phenocopy_labels: Mapping[str, np.ndarray],
    direction_labels: Mapping[str, np.ndarray],
    top_y_pcs: int,
    top_de_idx: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Run P1–P4 probes for every representation present in ``reps``.

    ``reps[rep_name]`` is a dict with ``train``, ``val``, ``test`` arrays (some
    may be empty → the probe returns NaN and is skipped downstream).
    """
    results: dict[str, dict[str, Any]] = {}
    n_pcs = min(int(top_y_pcs), y_train_pca.shape[1])
    y_train_pcs = y_train_pca[:, :n_pcs]
    y_val_pcs = y_val_pca[:, :n_pcs]
    y_test_pcs = y_test_pca[:, :n_pcs]

    y_train_de = y_train_genes[:, top_de_idx]
    y_val_de = y_val_genes[:, top_de_idx]
    y_test_de = y_test_genes[:, top_de_idx]

    for rep_name, rep in reps.items():
        rep_train = rep.get("train", np.zeros((0, 0), dtype=np.float32))
        rep_val = rep.get("val", np.zeros((0, 0), dtype=np.float32))
        rep_test = rep.get("test", np.zeros((0, 0), dtype=np.float32))

        rep_results: dict[str, Any] = {
            "dim": int(rep_train.shape[1])
            if rep_train.ndim == 2 and rep_train.shape[1] > 0
            else int(rep_val.shape[1])
            if rep_val.ndim == 2
            else 0,
            "train_to_val": {},
            "train_to_test": {},
            "val_to_test": {},
        }

        # Train → eval probes (only if train rep exists)
        if rep_train.shape[0] > 0 and rep_train.shape[1] > 0:
            rep_results["train_to_val"]["P1_y_pca"] = _probe_regression(
                rep_train, rep_val, y_train_pcs, y_val_pcs
            )
            rep_results["train_to_test"]["P1_y_pca"] = _probe_regression(
                rep_train, rep_test, y_train_pcs, y_test_pcs
            )
            rep_results["train_to_test"]["P2_top_de"] = _probe_regression(
                rep_train, rep_test, y_train_de, y_test_de
            )
            rep_results["train_to_test"]["P3_phenocopy"] = _probe_classification(
                rep_train,
                rep_test,
                phenocopy_labels["train"],
                phenocopy_labels["test"],
                multiclass=True,
            )
            rep_results["train_to_test"]["P4_de_direction"] = _probe_classification(
                rep_train,
                rep_test,
                direction_labels["train"],
                direction_labels["test"],
                multiclass=False,
            )

        # Val → test probes (works even when train rep is missing, e.g., TabICL mean_pca)
        if rep_val.shape[0] > 0 and rep_val.shape[1] > 0 and rep_test.shape[0] > 0:
            rep_results["val_to_test"]["P1_y_pca"] = _probe_regression(
                rep_val, rep_test, y_val_pcs, y_test_pcs
            )
            rep_results["val_to_test"]["P2_top_de"] = _probe_regression(
                rep_val, rep_test, y_val_de, y_test_de
            )
            rep_results["val_to_test"]["P3_phenocopy"] = _probe_classification(
                rep_val,
                rep_test,
                phenocopy_labels["val"],
                phenocopy_labels["test"],
                multiclass=True,
            )
            rep_results["val_to_test"]["P4_de_direction"] = _probe_classification(
                rep_val,
                rep_test,
                direction_labels["val"],
                direction_labels["test"],
                multiclass=False,
            )

        results[rep_name] = rep_results
    return results


# --------------------------------------------------------------------------- #
# Logging helpers
# --------------------------------------------------------------------------- #


def _flatten_probe_metrics(results: Mapping[str, dict[str, Any]]) -> dict[str, float]:
    """Flatten probe results into wandb-friendly scalar keys."""
    flat: dict[str, float] = {}
    for rep_name, rep_res in results.items():
        for eval_mode, tasks in rep_res.items():
            if not isinstance(tasks, dict):
                continue
            for task_name, metrics in tasks.items():
                if not isinstance(metrics, dict):
                    continue
                for metric_name, v in metrics.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        if np.isnan(v):
                            continue
                        key = f"probe/{rep_name}/{eval_mode}/{task_name}/{metric_name}"
                        flat[key] = float(v)
    return flat


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    log.info("=" * 80)
    log.info("TFM Representation Probing (Q3)")
    log.info("=" * 80)
    log.info("Config:\n%s", OmegaConf.to_yaml(cfg))

    pl.seed_everything(cfg.get("seed", 42), workers=True)

    # Output + wandb
    if cfg.get("output_dir"):
        output_dir = Path(cfg.output_dir)
        sweep_folder = output_dir.name
    else:
        hc = HydraConfig.get()
        cn = hc.job.config_name.replace("/", "_")
        sweep_folder = f"{cn}_fold{cfg.data.split_id}"
        project = (
            cfg.logger.project
            if cfg.get("logger") and cfg.logger.get("project")
            else "default"
        )
        output_dir = Path(cfg.data.base_output_dir) / project / sweep_folder
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info("Output dir: %s", output_dir)

    wandb_logger = None
    if cfg.get("logger") and cfg.logger.get("enabled", False):
        logger_cfg = OmegaConf.to_container(cfg.logger, resolve=True)
        if not isinstance(logger_cfg, dict):
            raise TypeError("logger config must resolve to a mapping.")
        base_url = logger_cfg.pop("base_url", None)
        if isinstance(base_url, str) and base_url:
            os.environ["WANDB_BASE_URL"] = base_url
        logger_cfg["name"] = sweep_folder
        logger_cfg.pop("enabled", None)
        wandb_logger = instantiate(OmegaConf.create(logger_cfg))
        if callable(wandb_logger):
            wandb_logger = wandb_logger()

    # Datamodule
    dm = instantiate(cfg.datamodule)
    dm.setup()
    adata = dm.adata_rna
    if adata is None:
        raise RuntimeError("datamodule.setup did not populate adata_rna.")
    control_label = str(cfg.data.control_label)
    batch_key_cfg = cfg.model.get("batch_key", "Batch")
    batch_key = str(batch_key_cfg) if batch_key_cfg not in (None, "", "None") else None
    split_json_path = Path(str(cfg.data.split_json_path))
    fold_id = int(cfg.data.split_id)
    seed = int(cfg.get("seed", 42))

    # Canonical perturbation_key = model config's perturbation_key ("perturbation");
    # actual column in adata may differ (datamodule resolves casing).
    perturbation_key = str(cfg.model.get("perturbation_key", "perturbation"))
    perturbation_col = getattr(dm, "perturbation_col", perturbation_key)
    if perturbation_col not in adata.obs:
        raise KeyError(f"Missing perturbation column '{perturbation_col}' in AnnData.")
    adata.obs[perturbation_key] = (
        adata.obs[perturbation_col]
        .astype(str)
        .map(lambda x: normalize_perturbation_label(x, control_label))
    )

    # RNA logFC pseudobulk
    adata_logfc = _build_rna_logfc_adata(
        adata=adata,
        perturbation_key=perturbation_key,
        batch_key=batch_key,
        control_label=control_label,
    )
    gene_matrix = np.asarray(adata_logfc.layers["mean"], dtype=np.float32)
    pert_labels = adata_logfc.obs[perturbation_key].astype(str).to_numpy()
    gene_index = {p: i for i, p in enumerate(pert_labels.tolist())}
    gene_names = adata_logfc.var_names.astype(str).tolist()
    log.info(
        "[probe] gene_matrix=%s n_perts=%d n_genes=%d",
        gene_matrix.shape,
        gene_matrix.shape[0],
        gene_matrix.shape[1],
    )

    # Splits
    fold_splits = load_split_json(split_json_path=split_json_path, split_id=fold_id)
    split_labels = _build_split_labels(
        fold_splits={
            k: _normalize_labels(v, control_label) for k, v in fold_splits.items()
        },
        control_label=control_label,
        gene_index=gene_index,
    )
    log.info(
        "[probe] split sizes: train=%d val=%d test=%d",
        len(split_labels["train"]),
        len(split_labels["val"]),
        len(split_labels["test"]),
    )

    # X features (concat per-modality PCA)
    x_pca_n = int(cfg.model.get("x_pca_n_components", 64))
    scale_rep = bool(cfg.model.get("scale_representation", True))
    # Modality paths — resolve DictConfig via OmegaConf
    mod_paths_cfg = cfg.model.get("modality_pickle_paths", {})
    if isinstance(mod_paths_cfg, DictConfig):
        mod_paths = OmegaConf.to_container(mod_paths_cfg, resolve=True)
    else:
        mod_paths = dict(mod_paths_cfg)
    if not mod_paths:
        raise ValueError("modality_pickle_paths is empty.")
    x_splits = _build_concat_x_pca(
        modality_pickle_paths=mod_paths,
        split_labels=split_labels,
        control_label=control_label,
        x_pca_n_components=x_pca_n,
        scale_representation=scale_rep,
    )
    log.info(
        "[probe] x_concat: train=%s val=%s test=%s",
        x_splits["x_train"].shape,
        x_splits["x_val"].shape,
        x_splits["x_test"].shape,
    )

    # Y features (PCA on train logFC)
    y_pca_n = int(cfg.model.get("y_pca_n_components", 128))
    y_train = np.vstack(
        [gene_matrix[gene_index[p]] for p in split_labels["train"]]
    ).astype(np.float32)
    y_val = (
        np.vstack([gene_matrix[gene_index[p]] for p in split_labels["val"]]).astype(
            np.float32
        )
        if split_labels["val"]
        else np.zeros((0, gene_matrix.shape[1]), dtype=np.float32)
    )
    y_test = (
        np.vstack([gene_matrix[gene_index[p]] for p in split_labels["test"]]).astype(
            np.float32
        )
        if split_labels["test"]
        else np.zeros((0, gene_matrix.shape[1]), dtype=np.float32)
    )

    scale_y = bool(cfg.model.get("scale_genes", False))
    y_scaler = StandardScaler() if scale_y else None
    y_train_scaled = (
        y_scaler.fit_transform(y_train) if y_scaler is not None else y_train
    )
    y_val_scaled = (
        y_scaler.transform(y_val)
        if y_scaler is not None and y_val.shape[0] > 0
        else y_val
    )
    y_test_scaled = (
        y_scaler.transform(y_test)
        if y_scaler is not None and y_test.shape[0] > 0
        else y_test
    )

    y_rank = min(y_pca_n, y_train_scaled.shape[0], y_train_scaled.shape[1])
    y_pca = PCA(n_components=y_rank)
    y_train_pca = y_pca.fit_transform(y_train_scaled).astype(np.float32)
    y_val_pca = (
        y_pca.transform(y_val_scaled).astype(np.float32)
        if y_val_scaled.shape[0] > 0
        else np.zeros((0, y_rank), dtype=np.float32)
    )
    y_test_pca = (
        y_pca.transform(y_test_scaled).astype(np.float32)
        if y_test_scaled.shape[0] > 0
        else np.zeros((0, y_rank), dtype=np.float32)
    )
    log.info(
        "[probe] y_pca: train=%s val=%s test=%s",
        y_train_pca.shape,
        y_val_pca.shape,
        y_test_pca.shape,
    )

    # DEGs + top-DE gene indices
    probe_cfg_raw = cfg.get("probe", None)
    if isinstance(probe_cfg_raw, DictConfig):
        probe_cfg: Mapping[str, Any] = OmegaConf.to_container(
            probe_cfg_raw, resolve=True
        )  # type: ignore[assignment]
    elif isinstance(probe_cfg_raw, dict):
        probe_cfg = probe_cfg_raw
    else:
        probe_cfg = {}
    top_de_k = int(probe_cfg.get("top_de_k", 20))
    top_y_pcs = int(probe_cfg.get("top_y_pcs", 20))
    phenocopy_k = int(probe_cfg.get("phenocopy_k", 10))
    tabicl_n_components = int(probe_cfg.get("tabicl_n_components", 20))
    tabpfn_embedding_k = int(probe_cfg.get("tabpfn_embedding_k", 20))
    tabpfn_cv_folds = int(probe_cfg.get("tabpfn_cv_folds", 5))

    Path(
        cfg.model.get(
            "presage_data_root", "/hpc/projects/icd.fast.ops/multpert/presage/data"
        )
    )
    degs_cache_dir = cfg.model.get("degs_cache_dir", None)
    deg_cache_path = (
        Path(str(degs_cache_dir))
        if degs_cache_dir not in (None, "None", "")
        else (output_dir / "degs_cache")
    )
    degs = compute_or_load_presage_degs(
        adata=adata,
        perturbation_key=perturbation_key,
        control_label=control_label,
        cache_dir=deg_cache_path,
        top_n_genes=2000,
    )
    try:
        top_de_idx = _top_de_gene_indices(
            degs=degs,
            gene_names=gene_names,
            train_labels=split_labels["train"],
            top_k=top_de_k,
        )
    except ValueError as exc:
        log.warning(
            "[probe] DE gene indices unavailable (%s); falling back to top-40 absolute",
            exc,
        )
        top_de_idx = np.argsort(-np.abs(y_train).mean(axis=0))[: 2 * top_de_k]
    log.info("[probe] top-DE genes selected: %d", len(top_de_idx))

    # Phenocopy cluster labels
    km_train, km_val = _phenocopy_cluster_labels(
        y_train_pca, y_val_pca, phenocopy_k, seed
    )
    _, km_test = _phenocopy_cluster_labels(y_train_pca, y_test_pca, phenocopy_k, seed)
    phenocopy_labels = {"train": km_train, "val": km_val, "test": km_test}

    # DE direction labels: majority sign of top-20 DE gene logFC (per perturbation)
    def _direction_label(y: np.ndarray) -> np.ndarray:
        if y.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        sub = y[:, top_de_idx]
        return (sub.mean(axis=1) > 0).astype(np.int64)

    direction_labels = {
        "train": _direction_label(y_train),
        "val": _direction_label(y_val),
        "test": _direction_label(y_test),
    }

    # TFM representations
    backend = _detect_model_backend(str(cfg.model._target_))
    reps: dict[str, dict[str, np.ndarray]] = {}
    reps["x_pca"] = {
        "train": x_splits["x_train"],
        "val": x_splits["x_val"],
        "test": x_splits["x_test"],
    }

    tfm_meta: dict[str, Any] = {"backend": backend}
    t0 = time.perf_counter()
    if backend == "tabpfn":
        tabpfn_kwargs_cfg = cfg.model.get("tabpfn_regressor", {})
        tabpfn_kwargs = (
            OmegaConf.to_container(tabpfn_kwargs_cfg, resolve=True)
            if isinstance(tabpfn_kwargs_cfg, DictConfig)
            else dict(tabpfn_kwargs_cfg)
        )
        tabpfn_kwargs = {k: v for k, v in tabpfn_kwargs.items() if v is not None}
        # Cap n_estimators to 4 for speed (embedding extraction is the bottleneck,
        # averaging over n_est is done internally — predictive quality of each
        # fit isn't what matters here, only that the representation reflects
        # conditioning on the target).
        tabpfn_kwargs.setdefault("n_estimators", 4)
        tabpfn_kwargs["n_estimators"] = min(int(tabpfn_kwargs["n_estimators"]), 4)
        hidden_emb, mean_pca = _extract_tabpfn_embeddings(
            x_train_pca=x_splits["x_train"],
            y_train_pca=y_train_pca,
            x_splits={
                "train": x_splits["x_train"],
                "val": x_splits["x_val"],
                "test": x_splits["x_test"],
            },
            n_components=tabpfn_embedding_k,
            n_cv_folds=tabpfn_cv_folds,
            tabpfn_kwargs=tabpfn_kwargs,
        )
        reps["hidden_emb"] = hidden_emb
        reps["mean_pca"] = mean_pca
        tfm_meta["tabpfn_kwargs"] = tabpfn_kwargs
        tfm_meta["tabpfn_embedding_k"] = tabpfn_embedding_k
        tfm_meta["tabpfn_cv_folds"] = tabpfn_cv_folds

    elif backend == "tabicl":
        tabicl_kwargs_cfg = cfg.model.get("tabicl_regressor", {})
        tabicl_kwargs = (
            OmegaConf.to_container(tabicl_kwargs_cfg, resolve=True)
            if isinstance(tabicl_kwargs_cfg, DictConfig)
            else dict(tabicl_kwargs_cfg)
        )
        tabicl_kwargs = {k: v for k, v in tabicl_kwargs.items() if v is not None}
        # Honour n_estimators from baseline; keep norm_methods/outlier_threshold matched
        preds = _extract_tabicl_predictions(
            x_train_pca=x_splits["x_train"],
            y_train_pca=y_train_pca,
            x_splits={"val": x_splits["x_val"], "test": x_splits["x_test"]},
            n_components=tabicl_n_components,
            tabicl_kwargs=tabicl_kwargs,
        )
        reps["mean_pca"] = {
            "train": np.zeros((0, tabicl_n_components), dtype=np.float32),
            "val": preds["val"],
            "test": preds["test"],
        }
        tfm_meta["tabicl_kwargs"] = tabicl_kwargs
        tfm_meta["tabicl_n_components"] = tabicl_n_components
    else:
        raise ValueError(f"unsupported backend: {backend}")
    log.info("[probe] TFM rep extraction done in %.1fs", time.perf_counter() - t0)

    # Probes
    log.info("[probe] running linear probes for reps=%s", list(reps.keys()))
    results = _run_all_probes(
        reps=reps,
        y_train_pca=y_train_pca,
        y_val_pca=y_val_pca,
        y_test_pca=y_test_pca,
        y_train_genes=y_train,
        y_val_genes=y_val,
        y_test_genes=y_test,
        phenocopy_labels=phenocopy_labels,
        direction_labels=direction_labels,
        top_y_pcs=top_y_pcs,
        top_de_idx=top_de_idx,
    )

    flat = _flatten_probe_metrics(results)
    for k, v in flat.items():
        log.info("[probe] %s = %.4f", k, v)

    # Log to wandb
    if wandb_logger is not None:
        try:
            wandb_logger.log_metrics(flat, step=0)
        except Exception as exc:
            log.warning("[probe] wandb log_metrics failed: %s", exc)
        try:
            exp = getattr(wandb_logger, "experiment", None)
            if exp is not None and hasattr(exp, "config"):
                exp.config.update(
                    {
                        "probe_config": {
                            "top_y_pcs": top_y_pcs,
                            "top_de_k": top_de_k,
                            "phenocopy_k": phenocopy_k,
                            "tabicl_n_components": tabicl_n_components,
                            "backend": backend,
                        }
                    },
                    allow_val_change=True,
                )
        except Exception as exc:
            log.warning("[probe] wandb config update failed: %s", exc)
        if hasattr(wandb_logger, "finalize"):
            wandb_logger.finalize("success")

    # Save payload
    payload = {
        "fold_id": fold_id,
        "dataset": str(cfg.data.dataset),
        "backend": backend,
        "split_sizes": {k: len(v) for k, v in split_labels.items()},
        "rep_dims": {
            k: {
                sn: int(rep[sn].shape[1])
                if rep[sn].ndim == 2 and rep[sn].shape[0] > 0
                else 0
                for sn in rep
            }
            for k, rep in reps.items()
        },
        "top_de_idx": top_de_idx.tolist(),
        "probe_results": results,
        "flat_metrics": flat,
        "meta": tfm_meta,
    }
    out_path = output_dir / "probe_results.pkl"
    with out_path.open("wb") as f:
        pickle.dump(payload, f)
    (output_dir / "probe_results.json").write_text(
        json.dumps(
            {k: v for k, v in payload.items() if k != "probe_results"}, indent=2
        ),
        encoding="utf-8",
    )
    log.info("[probe] saved %s", out_path)
    log.info("=" * 80)
    log.info("Done.")
    log.info("=" * 80)


if __name__ == "__main__":
    main()
