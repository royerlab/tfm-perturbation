# mypy: ignore-errors
from __future__ import annotations

import json
import os
import pickle as pkl
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
import scanpy as sc
from numpy.typing import NDArray
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from tfm_perturbation.evaluation.presage_evaluation_suite import EvaluationSuite
from tfm_perturbation.evaluation.presage_metrics_utils import (
    SpheringTransform,
    _require_cupy,
    compute_squared_l2_norm,
    empirical_covariance,
    get_null_distribution_each_n,
    get_virtual_screen_scores,
    load_replogle_gene_sets,
    oas_covariance,
    resource_path,
    run_sphering_transform,
    sphering_transform,
)


class PresagePaperEvaluator:
    """Reproduce the PRESAGE paper evaluation metrics for predictions."""

    def __init__(
        self,
        var_names: Iterable[str],
        degs: Mapping[str, Iterable[str]],
        ctrl_cells: sc.AnnData,
        train_splits=np.array,
        single_cells: sc.AnnData = None,
        kvals: tuple[int] = (5, 10, 20, 50, 100, 200, 1000, 2000),
        only_normalized_mse: bool = False,
        include_version: bool = True,
        geneset_file: str = "None",
        perturbation_cluster_file: str = "None",
        ncells_per_perturbation_file: str = "None",
        dataset: str = "None",
        seed: str = "None",
        ctrl_mean: np.ndarray | None = None,
    ):
        self.var_names = var_names
        self.degs = degs
        self.ctrl_cells = ctrl_cells.X
        self.single_cells = single_cells
        self.train_perturbation_labels = train_splits
        self.only_normalized_mse = only_normalized_mse
        self.kvals = kvals
        self.kvals_cached = kvals
        self.include_version = include_version
        self.geneset_file = geneset_file
        self.perturbation_cluster_file = perturbation_cluster_file
        self.ncells_per_perturbation_file = ncells_per_perturbation_file
        self.dataset = dataset
        self.seed = seed

        feature_genes = self.single_cells.var.index
        grouped_adata = self.single_cells.obs.groupby("gene")
        perts = [pert_obs[0] for pert_obs in grouped_adata]
        self.pert_mean = np.array(
            [
                np.asarray(
                    np.mean(self.single_cells[pert_obs[1].index].X, axis=0)
                ).reshape(-1)
                for pert_obs in grouped_adata
            ]
        )
        self.pert_mean = pd.DataFrame(
            self.pert_mean,
            index=perts,
            columns=feature_genes,
        )
        if ctrl_mean is not None:
            self.pert_mean -= ctrl_mean
        self.pert_mean = self.pert_mean.loc[
            self.pert_mean.index.isin(self.train_perturbation_labels), :
        ]

    def _package_result(self, pert, tgt_vector, pred_vector):
        result = pd.DataFrame(
            data=np.vstack([tgt_vector, pred_vector]),
            index=pd.Index(["tgt", "pred"], name=pert),
            columns=self.var_names,
        )
        pert_degs = self.degs.get(result.index.name)
        if pert_degs is None:
            # Perturbation has no DEGs entry — return full result as both
            # filtered and unfiltered so downstream metrics still work.
            return result, result
        degs = [x for x in pert_degs if x in result]
        if not degs:
            return result, result
        return result[degs], result

    def __call__(
        self,
        pert_keys: Iterable[str],
        tgts: NDArray,
        preds: NDArray,
        test: bool,
        only_embedding: bool = False,
        both_embedding: bool = False,
    ) -> Mapping[str, float]:
        """Compute the full paper metric suite for one split."""
        self.only_embedding = only_embedding
        self.both_embedding = both_embedding
        if test:
            self.kvals = self.kvals_cached
        else:
            self.kvals = (20, 200)

        training_datapoints = np.array(self.train_perturbation_labels)
        all_evals = {}
        self.all_single_evals = {}
        evals = self.evaluate(pert_keys, tgts, preds, test)
        if hasattr(self.eval_suite, "ground_truth_virtual_screen_perts"):
            self.ground_truth_virtual_screen_perts = (
                self.eval_suite.ground_truth_virtual_screen_perts
            )

        all_evals.update(evals)
        self.all_single_evals.update(self.each_perturbation_eval)
        self.eval_suite.evals_df["cluster"] = "all"

        temp_eval_suite_df = None
        if test:
            p_clusts = {"all": pert_keys}
            has_effect_subset = False
            if (self.ncells_per_perturbation_file != "None") and os.path.isfile(
                self.ncells_per_perturbation_file
            ):
                self.compute_norms(pert_keys, preds, tgts)
                p_clusts["perturbations_with_effect"] = self.perturbations_with_effect
                has_effect_subset = True
                norm_auroc, norm_avgp = self.evaluate_norm_prediction(pert_keys)
                self.eval_suite.evals_df.loc[self.eval_suite.evals_df.shape[0], :] = [
                    "effect_prediction",
                    "na",
                    "na",
                    "norm_auroc",
                    norm_auroc,
                    "all",
                ]
                self.eval_suite.evals_df.loc[self.eval_suite.evals_df.shape[0], :] = [
                    "effect_prediction",
                    "na",
                    "na",
                    "norm_avgp",
                    norm_avgp,
                    "all",
                ]
                evals["effect_prediction_norm_auroc"] = norm_auroc
                evals["effect_prediction_norm_avgp"] = norm_avgp
                all_evals = evals

            if os.path.isfile(self.perturbation_cluster_file):
                with open(self.perturbation_cluster_file, encoding="utf-8") as f:
                    perturbation_clusts = json.load(f)
                for clust, perts in perturbation_clusts.items():
                    p_clusts[clust] = perts
                    if has_effect_subset:
                        perts = np.array(perts)
                        perts = perts[
                            np.isin(perts, p_clusts["perturbations_with_effect"])
                        ]
                        p_clusts["perturbations_with_effect;" + clust] = list(perts)

            temp_eval_suite_df = self.eval_suite.evals_df[
                self.eval_suite.evals_df.metric_category.isin(
                    ["virtual_screen", "effect_prediction", "phenocopy"]
                )
            ]
            self.eval_suite.evals_df = pd.DataFrame(
                columns=self.eval_suite.evals_df.columns
            )

            for clust, perts in p_clusts.items():
                saved_perts = perts.copy()
                perts = np.array(perts)[
                    np.isin(perts, training_datapoints, invert=True)
                ]
                subset_single_evals = {
                    p: self.all_single_evals[p]
                    for p in perts
                    if p in self.all_single_evals
                }
                subset_evals = pd.DataFrame(subset_single_evals).T.mean(0)

                subset_single_evals_train = {
                    p: self.all_single_evals[p]
                    for p in training_datapoints[
                        np.isin(training_datapoints, saved_perts)
                    ]
                    if p in self.all_single_evals
                }
                subset_evals_train = pd.DataFrame(subset_single_evals_train).T.mean(0)

                for m, v in subset_evals.items():
                    k = m.split("_")[-1]
                    met = "_".join(m.split("_")[:-1])
                    self.eval_suite.evals_df.loc[
                        self.eval_suite.evals_df.shape[0], :
                    ] = [
                        "cluster",
                        "na",
                        k,
                        met,
                        v,
                        clust,
                    ]
                    if "mse" in met:
                        if met == "mse":
                            norm = subset_evals.loc[f"norm_{k}"]
                        elif met == "mse_unionde":
                            norm = subset_evals.loc[f"norm_unionde_{k}"]
                        else:
                            norm = np.nan
                        if np.isfinite(norm):
                            self.eval_suite.evals_df.loc[
                                self.eval_suite.evals_df.shape[0], :
                            ] = [
                                "cluster",
                                "na",
                                k,
                                f"normalized_{met}",
                                v / norm,
                                clust,
                            ]

                for m, v in subset_evals_train.items():
                    k = m.split("_")[-1]
                    met = "_".join(m.split("_")[:-1])
                    self.eval_suite.evals_df.loc[
                        self.eval_suite.evals_df.shape[0], :
                    ] = [
                        "train_cluster",
                        "na",
                        k,
                        met,
                        v,
                        clust,
                    ]

        if temp_eval_suite_df is not None:
            self.eval_suite.evals_df = pd.concat(
                [self.eval_suite.evals_df, temp_eval_suite_df]
            )

        self.eval_dfs = self.eval_suite.evals_df
        del self.results
        del self.unfiltered_results
        return all_evals

    def evaluate_norm_prediction(self, pert_keys: Iterable[str]):
        """Return norm-prediction metrics for held-out perturbations."""
        norm_pred = self.norm_pred[
            np.isin(pert_keys, self.train_perturbation_labels, invert=True)
        ]
        test_p_with_effect = self.perturbations_with_effect[
            np.isin(
                self.perturbations_with_effect,
                self.train_perturbation_labels,
                invert=True,
            )
        ]
        test_pert_keys = pert_keys[
            np.isin(pert_keys, self.train_perturbation_labels, invert=True)
        ]
        bool_vec = np.isin(test_pert_keys, test_p_with_effect)
        norm_rank = rankdata(norm_pred, method="max")
        norm_rank = norm_rank / len(norm_rank)
        if len(np.unique(bool_vec)) == 2:
            auroc = roc_auc_score(bool_vec, norm_rank)
            avgp = average_precision_score(bool_vec, norm_rank)
        else:
            auroc = np.nan
            avgp = np.nan
        return auroc, avgp

    def compute_norms(self, pert_keys: Iterable[str], preds: NDArray, tgts: NDArray):
        """Compute per-perturbation norm statistics for predictions and targets."""
        with open(self.ncells_per_perturbation_file, encoding="utf-8") as f_in:
            ncells_per_pert = json.load(f_in)
        ncells = np.array([ncells_per_pert[p] for p in ncells_per_pert])
        X = self.single_cells.X
        if hasattr(X, "toarray"):
            n = X.shape[0]
            mean_vec = np.asarray(X.mean(axis=0)).ravel()
            covariance_matrix = np.asarray((X.T @ X).todense()) / (n - 1) - (
                n / (n - 1)
            ) * np.outer(mean_vec, mean_vec)
            single_cells = X.toarray()
        else:
            single_cells = X
            covariance_matrix = np.cov(single_cells.T)
        norm_tgt = compute_squared_l2_norm(
            tgts, covariance_matrix, ncells, unbiased=False
        )
        norm_pred = compute_squared_l2_norm(
            preds, covariance_matrix, ncells, unbiased=False
        )
        self.norm_tgt = norm_tgt
        self.norm_pred = norm_pred

        os.makedirs("cache", exist_ok=True)
        cache_file = f"./cache/{self.dataset}_{self.seed}_null.pkl"
        if not os.path.isfile(cache_file):
            single_cells = sc.AnnData(single_cells)
            single_cells.obs = self.single_cells.obs
            null_distribution = get_null_distribution_each_n(
                single_cells, covariance_matrix, ncells, False
            )
            with open(cache_file, "wb") as f_out:
                pkl.dump(null_distribution, f_out)
        else:
            with open(cache_file, "rb") as f_in:
                null_distribution = pkl.load(f_in)

        ncells = np.array([ncells_per_pert[p] for p in pert_keys])
        significant = []
        pval_threshold = 5e-2
        self.null_dist = null_distribution
        self.ncells = ncells
        for i, n in enumerate(ncells):
            null_vec = null_distribution[n]
            bool_vec = self.norm_tgt[i] < null_vec
            signif = np.mean(bool_vec)
            significant.append(signif < pval_threshold)
        significant = np.array(significant)
        self.norm_tgt = np.array(self.norm_tgt)
        self.perturbations_with_effect = pert_keys[significant]

    def evaluate(
        self, pert_keys: Iterable[str], tgts: NDArray, preds: NDArray, test: bool
    ) -> Mapping[str, float]:
        """Run the paper evaluation and return the metric mapping."""
        assert len(pert_keys) == tgts.shape[0] == preds.shape[0]
        if not self.only_embedding:
            assert tgts.shape[1] == preds.shape[1]
            if hasattr(self, "results"):
                results = self.results
                unfiltered_results = self.unfiltered_results
            else:
                results = [
                    self._package_result(x, y, z)[0]
                    for x, y, z in zip(pert_keys, tgts, preds)
                    if x in self.degs
                ]
                unfiltered_results = [
                    self._package_result(x, y, z)[1]
                    for x, y, z in zip(pert_keys, tgts, preds)
                    if x in self.degs
                ]
                self.results = results
                self.unfiltered_results = unfiltered_results
        else:
            preds = pd.DataFrame(preds, index=pert_keys)
            tgts = pd.DataFrame(tgts, index=pert_keys)
            self.results = (preds, tgts)
            self.unfiltered_results = (preds, tgts)
            results = (preds, tgts)
            unfiltered_results = (preds, tgts)

        if not self.only_embedding:
            test_functions = [
                "avg_normalized_mse_topk_de",
                "pn_mse_topk_de",
                "avg_normalized_mse_topk_unionde",
                "pn_mse_topk_unionde",
                "avg_cossim_topk_de",
                "avg_cossim_topk_unionde",
                "avg_cossim_topk_unionde_ntcmean",
                "avg_cossim_topk_de_ntcmean",
                "avg_pearson_topk_de",
                "avg_pearson_topk_unionde",
                "geom/similarity_knn",
                "phenocopy/phenocopy_virtual_screen",
                "virtual_screen",
            ]
            val_functions = [
                "avg_normalized_mse_topk_de",
                "avg_normalized_mse_topk_unionde",
                "avg_cossim_topk_de",
                "avg_cossim_topk_unionde",
            ]
        else:
            val_functions = []
            test_functions = [
                "geom/similarity_knn",
                "phenocopy/phenocopy_virtual_screen",
            ]

        evals = {}
        self.each_perturbation_eval = {}
        if test:
            self.eval_suite = EvaluationSuite(
                results,
                unfiltered_results,
                test_functions,
                self.train_perturbation_labels,
                self.ctrl_cells,
                self.pert_mean,
                self.kvals,
                self.geneset_file,
                self.perturbation_cluster_file,
                self.only_embedding,
                self.both_embedding,
            )
            self.eval_suite(train=False)
            evals = self.eval_suite.evals
            self.each_perturbation_eval.update(self.eval_suite.each_perturbation_eval)
        else:
            self.eval_suite = EvaluationSuite(
                results,
                unfiltered_results,
                val_functions,
                self.train_perturbation_labels,
                self.ctrl_cells,
                self.pert_mean,
                self.kvals,
                self.geneset_file,
                self.perturbation_cluster_file,
                self.only_embedding,
            )
            self.eval_suite(train=True)
            evals = self.eval_suite.evals
        return evals


# Backward-compat alias while downstream imports are updated.
Evaluator = PresagePaperEvaluator

__all__ = [
    "Evaluator",
    "PresagePaperEvaluator",
    "SpheringTransform",
    "_require_cupy",
    "compute_squared_l2_norm",
    "empirical_covariance",
    "get_null_distribution_each_n",
    "get_virtual_screen_scores",
    "load_replogle_gene_sets",
    "oas_covariance",
    "resource_path",
    "run_sphering_transform",
    "sphering_transform",
]
