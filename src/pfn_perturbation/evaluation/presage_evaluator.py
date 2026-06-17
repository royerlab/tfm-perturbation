"""Wrapper around vendored PRESAGE evaluator for pfn_perturbation."""

from __future__ import annotations

import math

import anndata as ad  # type: ignore[import-untyped]
import numpy as np

from pfn_perturbation.evaluation.presage_paper_evaluator import (
    Evaluator as PresagePaperEvaluator,
)


def _pick_metric(
    metrics: dict[str, float],
    exact_candidates: list[str],
    prefix_candidates: list[str],
) -> float | None:
    for candidate in exact_candidates:
        if candidate in metrics:
            val = float(metrics[candidate])
            if not math.isnan(val):
                return val
    for prefix in prefix_candidates:
        prefixed = sorted(k for k in metrics if k.startswith(prefix))
        for k in prefixed:
            val = float(metrics[k])
            if not math.isnan(val):
                return val
    return None


class PresageEvaluatorWrapper:
    """Evaluate PRESAGE predictions using vendored PRESAGE metrics."""

    def __init__(
        self,
        var_names: list[str],
        degs: dict[str, list[str]],
        ctrl_cells: ad.AnnData,
        train_splits: np.ndarray,
        single_cells: ad.AnnData,
        dataset: str,
        seed: int,
        geneset_file: str = "None",
        perturbation_cluster_file: str = "None",
        ncells_per_perturbation_file: str = "None",
        ctrl_mean: np.ndarray | None = None,
    ) -> None:
        self._evaluator = PresagePaperEvaluator(
            var_names=var_names,
            degs=degs,
            ctrl_cells=ctrl_cells,
            train_splits=train_splits,
            single_cells=single_cells,
            ctrl_mean=ctrl_mean,
            dataset=str(dataset),
            seed=str(seed),
            geneset_file=geneset_file,
            perturbation_cluster_file=perturbation_cluster_file,
            ncells_per_perturbation_file=ncells_per_perturbation_file,
        )

    def evaluate_split(
        self,
        pert_keys: np.ndarray,
        tgts: np.ndarray,
        preds: np.ndarray,
        test: bool,
        train_pert_keys: np.ndarray | None = None,
        train_tgts: np.ndarray | None = None,
    ) -> tuple[dict[str, float], dict[str, float | None]]:
        """Run evaluator for one split and derive stable summary metrics.

        Parameters
        ----------
        pert_keys : np.ndarray
            Perturbation labels for the evaluated cells.
        tgts : np.ndarray
            Ground-truth target responses.
        preds : np.ndarray
            Predicted target responses.
        test : bool
            Whether this is the held-out test split.
        train_pert_keys, train_tgts
            Optional training perturbation ground truth.  When provided and
            ``test=True``, the training data is concatenated (using ground
            truth as both target and prediction) so that phenocopy metrics
            can access training perturbations in the geometric space.
        """
        # Clear cached results so each call gets fresh data.
        for attr in ("results", "unfiltered_results"):
            if hasattr(self._evaluator, attr):
                delattr(self._evaluator, attr)

        # Concatenate training ground truth for phenocopy evaluation.
        if test and train_pert_keys is not None and train_tgts is not None:
            pert_keys = np.concatenate([pert_keys, train_pert_keys])
            tgts = np.vstack([tgts, train_tgts])
            preds = np.vstack([preds, train_tgts])  # GT as "prediction"

        raw_metrics = self._evaluator(
            pert_keys=pert_keys,
            tgts=tgts,
            preds=preds,
            test=test,
        )
        raw_metrics = {str(k): float(v) for k, v in raw_metrics.items()}

        summary = {
            "cosine_similarity": _pick_metric(
                raw_metrics,
                exact_candidates=[
                    "avg_cossim_top20_unionde",
                    "avg_cossim_top20_de",
                    "avg_cossim_top10_unionde",
                    "avg_cossim_top10_de",
                ],
                prefix_candidates=["avg_cossim_top"],
            ),
            "mse": _pick_metric(
                raw_metrics,
                exact_candidates=[
                    "avg_normalized_mse_top20_unionde",
                    "avg_normalized_mse_top20_de",
                    "mse_top20_de",
                ],
                prefix_candidates=[
                    "avg_normalized_mse_top",
                    "mse_top",
                ],
            ),
            "auroc": _pick_metric(
                raw_metrics,
                exact_candidates=[
                    "phenocopy_auroc_local_mad_4",
                    "geom_similarity_knn_auroc",
                ],
                prefix_candidates=[
                    "phenocopy_auroc_local_mad_4",
                    "geom_similarity_knn_auroc",
                    "phenocopy_auroc_local_mad",
                ],
            ),
            "recall_at_10": _pick_metric(
                raw_metrics,
                exact_candidates=[
                    "phenocopy_recall_10",
                    "geom_similarity_knn_recall",
                ],
                prefix_candidates=[
                    "phenocopy_recall_10",
                    "geom_similarity_knn_recall",
                ],
            ),
            # Paper-style cosine metrics (with training perturbation mean subtraction).
            "paper_cosine_top20_de": _pick_metric(
                raw_metrics,
                exact_candidates=["avg_cossim_top20_de"],
                prefix_candidates=[],
            ),
            "paper_cosine_top20_unionde": _pick_metric(
                raw_metrics,
                exact_candidates=["avg_cossim_top20_unionde"],
                prefix_candidates=[],
            ),
            "paper_cosine_top200_de": _pick_metric(
                raw_metrics,
                exact_candidates=["avg_cossim_top200_de"],
                prefix_candidates=[],
            ),
            "paper_cosine_top200_unionde": _pick_metric(
                raw_metrics,
                exact_candidates=["avg_cossim_top200_unionde"],
                prefix_candidates=[],
            ),
            # Paper-style relative MSE metrics (normalized by zero-vector baseline).
            "paper_relative_mse_top20_de": _pick_metric(
                raw_metrics,
                exact_candidates=["avg_normalized_mse_top20_de"],
                prefix_candidates=[],
            ),
            "paper_relative_mse_top20_unionde": _pick_metric(
                raw_metrics,
                exact_candidates=["avg_normalized_mse_top20_unionde"],
                prefix_candidates=[],
            ),
            "paper_relative_mse_top200_de": _pick_metric(
                raw_metrics,
                exact_candidates=["avg_normalized_mse_top200_de"],
                prefix_candidates=[],
            ),
            "paper_relative_mse_top200_unionde": _pick_metric(
                raw_metrics,
                exact_candidates=["avg_normalized_mse_top200_unionde"],
                prefix_candidates=[],
            ),
            # Paper-style phenocopy metrics.
            "paper_phenocopy_recall_at_10": _pick_metric(
                raw_metrics,
                exact_candidates=["phenocopy_recall_10"],
                prefix_candidates=[],
            ),
            "paper_phenocopy_auroc": _pick_metric(
                raw_metrics,
                exact_candidates=["phenocopy_auroc_local_mad_4"],
                prefix_candidates=["phenocopy_auroc_local_mad"],
            ),
            # Paper-style geometric kNN metrics.
            "paper_geom_knn_recall_at_10": _pick_metric(
                raw_metrics,
                exact_candidates=["geom_similarity_knn_recall"],
                prefix_candidates=["geom_similarity_knn_recall"],
            ),
            "paper_geom_knn_auroc": _pick_metric(
                raw_metrics,
                exact_candidates=["geom_similarity_knn_auroc"],
                prefix_candidates=["geom_similarity_knn_auroc"],
            ),
        }
        return raw_metrics, summary
