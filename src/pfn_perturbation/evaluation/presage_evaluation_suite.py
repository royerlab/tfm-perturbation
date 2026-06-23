# mypy: ignore-errors
from __future__ import annotations

import json
import os
from typing import Iterable

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.spatial.distance import cosine
from scipy.stats import median_abs_deviation, pearsonr
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    mean_squared_error,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import kneighbors_graph

from pfn_perturbation.evaluation.presage_metrics_utils import (
    SpheringTransform,
    get_virtual_screen_scores,
)


class EvaluationSuite:
    """Compute PRESAGE-style top-k DE perturbation metrics for predictions."""

    def __init__(
        self,
        results: Iterable[pd.DataFrame],
        unfiltered_results: Iterable[pd.DataFrame],
        eval_functions: Iterable[str],
        train_perturbation_labels: np.array,
        control_cells: np.array,
        pert_mean: pd.DataFrame,
        kvals: tuple[int] = (5, 10, 20, 50, 100, 200, 1000),
        geneset_file: str = "None",
        perturbation_cluster_file: str = "None",
        only_embedding: bool = False,
        both_embedding: bool = False,
    ):
        self.only_embedding = only_embedding
        self.both_embedding = both_embedding

        self.results = results
        self.unfiltered_results = unfiltered_results
        self.ctrl_cells = control_cells
        self.pert_mean = pert_mean
        self.train_perturbation_labels = train_perturbation_labels
        self.kvals = kvals
        self.eval_functions = eval_functions
        self.geneset_file = geneset_file
        self.perturbation_cluster_file = perturbation_cluster_file
        self.evals = {}
        self.each_perturbation_eval = {}

        self.topk_eval_function_suite = {
            "mse_topk_de": self.mse_topk_de,
            "avg_mse_topk_de": self.avg_mse_topk_de,
            "avg_normalized_mse_topk_de": self.avg_normalized_mse_topk_de,
            "avg_normalized_mse_topk_unionde": self.avg_normalized_mse_topk_unionde,
            "pn_mse_topk_de": self.norm_normalized_mse_topk_de,
            "norm_error_unionde": self.norm_error_unionde,
            "norm_rel_error_unionde": self.norm_rel_error_unionde,
            "pn_mse_topk_unionde": self.norm_normalized_mse_topk_unionde,
            "avg_pearson_topk_de": self.avg_pearson_topk_de,
            "avg_pearson_topk_unionde": self.avg_pearson_topk_unionde,
            "avg_cossim_topk_de": self.avg_cossim_topk_de,
            "avg_cossim_topk_unionde": self.avg_cossim_topk_unionde,
            "avg_cossim_topk_unionde_ntcmean": self.avg_cossim_topk_unionde_ntcmean,
            "avg_cossim_topk_de_ntcmean": self.avg_cossim_topk_de_ntcmean,
        }
        self.nontopk_eval_function_suite = {
            "geom/similarity_knn": self.similarity_knn,
            "phenocopy/phenocopy_virtual_screen": self.phenocopy_virtual_screen,
        }
        self.done_geometric_preprocess = False

    def __call__(self, train: bool):
        """Run the full metric suite and return the aggregated results."""
        self.train = train
        if not self.only_embedding:
            self.results = [
                r
                for r in self.results
                if r.index.name not in self.train_perturbation_labels
            ]
            self.train_unfiltered_results = [
                r
                for r in self.unfiltered_results
                if r.index.name in self.train_perturbation_labels
            ]
            self.unfiltered_results = [
                r
                for r in self.unfiltered_results
                if r.index.name not in self.train_perturbation_labels
            ]

        self.evals_df = pd.DataFrame(
            columns=["metric_category", "geneset", "k", "metric", "val"]
        )

        if len(self.results) > 0:
            if not self.only_embedding:
                for k in self.kvals:
                    self._take_topk(k)
                    self._take_topk_union_degs(k)
                    self._take_topk_overlapping_degs(k)
                    for eval_name in self.eval_functions:
                        if eval_name in self.topk_eval_function_suite:
                            metric = eval_name.replace("topk", f"top{k}")
                            val = self.topk_eval_function_suite[eval_name]()
                            self.evals[metric] = val
                            self.evals_df.loc[self.evals_df.shape[0], :] = [
                                "univariate",
                                "na",
                                k,
                                eval_name,
                                val,
                            ]

            k_geom = np.array([1, 2, 5, 10, 20, 50, 100])
            k_geom = k_geom[k_geom < np.max(self.kvals)]

            if len(self.unfiltered_results) > 1:
                for eval_name in self.eval_functions:
                    if eval_name in self.nontopk_eval_function_suite:
                        eval_split = eval_name.split("/")
                        category = (
                            eval_split[0] if len(eval_split) == 2 else "virtual_screen"
                        )
                        for k in k_geom:
                            if not self.done_geometric_preprocess:
                                self.perturb_geometric_preprocess()
                                self.done_geometric_preprocess = True
                            self.current_k = k
                            if eval_name == "phenocopy/phenocopy_virtual_screen":
                                if k != k_geom[0]:
                                    continue
                                geom_metric = self.nontopk_eval_function_suite[
                                    eval_name
                                ]()
                                for m in geom_metric:
                                    self.evals.update({f"{m}": geom_metric[m]})
                                    self.evals_df.loc[self.evals_df.shape[0], :] = [
                                        category,
                                        "na",
                                        0,
                                        m,
                                        geom_metric[m],
                                    ]
                            else:
                                geom_metric = self.nontopk_eval_function_suite[
                                    eval_name
                                ](k)
                                for m in geom_metric:
                                    self.evals.update({f"{m}_{k}": geom_metric[m]})
                                    self.evals_df.loc[self.evals_df.shape[0], :] = [
                                        category,
                                        "na",
                                        k,
                                        m,
                                        geom_metric[m],
                                    ]

                k_virtual_screen_mad = [1, 2, 3, 4, 5]
                for k in k_virtual_screen_mad:
                    virtual_metric = self.virtual_screen(k)
                    for m in virtual_metric:
                        self.evals.update({f"{m}_{k}": virtual_metric[m]})
                        val = virtual_metric[m]
                        metric_name = m
                        if "positive" in m or "negative" in m:
                            geneset = "_".join(m.split("_")[:-2])
                            metric_name = "_".join(m.split("_")[-2:])
                        elif "spearman" in m:
                            geneset = "_".join(m.split("_")[:-1])
                            metric_name = "spearman"
                        else:
                            geneset = "na"
                        self.evals_df.loc[self.evals_df.shape[0], :] = [
                            "virtual_screen",
                            geneset,
                            k,
                            metric_name,
                            val,
                        ]

    def _take_topk(self, k):
        if k is None:
            k = self.results[0].shape[1]
        self.current_k = k

        min_n_genes = self.results[0].shape[1]
        for result in self.results:
            if result.shape[1] < min_n_genes:
                min_n_genes = result.shape[1]
        if min_n_genes < k:
            k = min_n_genes

        self.ranked_truth, self.ranked_pred, self.perts_order = [], [], []
        self.perts_order_union, self.feature_genes = [], []
        for result in self.results:
            temp_result_tgt = result.loc["tgt"]
            temp_result_pred = result.loc["pred"]
            self.ranked_truth.append(temp_result_tgt.values[:k])
            self.ranked_pred.append(temp_result_pred.values[:k])
            self.feature_genes.append(temp_result_tgt.index[:k])
            self.perts_order.append(result.index.name)

        self.ranked_truth = np.vstack(self.ranked_truth)
        self.ranked_pred = np.vstack(self.ranked_pred)

    def _take_topk_union_degs(self, k):
        deg_union = []
        for result in self.results:
            deg_union += list(result.loc["tgt"].index[:k])
        deg_union = np.unique(deg_union)

        self.ranked_truth_union, self.ranked_pred_union = [], []
        for uf_result in self.unfiltered_results:
            uf_result = uf_result.loc[:, ~uf_result.columns.duplicated()]
            tgt_union = uf_result.loc["tgt"].reindex(deg_union, fill_value=0.0).values
            pred_union = uf_result.loc["pred"].reindex(deg_union, fill_value=0.0).values
            self.ranked_truth_union.append(tgt_union)
            self.ranked_pred_union.append(pred_union)
            self.perts_order_union.append(uf_result.index.name)
        self.deg_union = deg_union
        self.ranked_truth_union = np.vstack(self.ranked_truth_union)
        self.ranked_pred_union = np.vstack(self.ranked_pred_union)

    def _take_topk_overlapping_degs(self, k):
        deg_overlap = {}
        for result in self.results:
            tgt = result.loc["tgt"]
            pred = result.loc["pred"]
            deg = list(tgt.index[:k])
            for i, g in enumerate(deg):
                if g not in deg_overlap:
                    deg_overlap[g] = {"tgt": [], "pred": []}
                deg_overlap[g]["tgt"].append(tgt.iloc[i])
                deg_overlap[g]["pred"].append(pred.iloc[i])
        self.ranked_truth_and_pred_overlap = {
            g: vals for g, vals in deg_overlap.items() if len(vals["tgt"]) >= 20
        }

    def mse_topk_de(self) -> float:
        """Return MSE over the concatenated top-k DE genes."""
        return mean_squared_error(self.ranked_truth, self.ranked_pred)

    def avg_mse_topk_de(self):
        """Return per-perturbation MSE over the top-k DE genes."""
        return [
            mean_squared_error(tgt, pred)
            for tgt, pred in zip(self.ranked_truth, self.ranked_pred)
        ]

    def avg_normalized_mse_topk_de(self) -> float:
        """Return MSE normalised by the zero-prediction MSE (top-k DE)."""
        counter = 0
        mse, norm = 0.0, 0.0
        for tgt, pred in zip(self.ranked_truth, self.ranked_pred):
            mse_added = mean_squared_error(tgt, pred)
            p = self.perts_order[counter]
            if p not in self.each_perturbation_eval:
                self.each_perturbation_eval[p] = {}
            self.each_perturbation_eval[p][f"mse_{self.current_k}"] = mse_added
            mse += mse_added
            norm += mean_squared_error(tgt, np.zeros_like(tgt))
            counter += 1
        return mse / norm

    def avg_normalized_mse_topk_unionde(self) -> float:
        """Return normalised MSE over the union top-k DE genes."""
        counter = 0
        mse, norm = 0.0, 0.0
        for tgt, pred in zip(self.ranked_truth_union, self.ranked_pred_union):
            mse_added = mean_squared_error(tgt, pred)
            mse += mse_added
            norm += mean_squared_error(tgt, np.zeros_like(tgt))
            p = self.perts_order_union[counter]
            if p not in self.each_perturbation_eval:
                self.each_perturbation_eval[p] = {}
            self.each_perturbation_eval[p][f"mse_union_{self.current_k}"] = mse_added
            counter += 1
        return mse / norm

    def norm_normalized_mse_topk_de(self) -> float:
        """Return quantile-normalised per-perturbation MSE (top-k DE)."""
        counter = 0
        all_norms, all_mses = [], []
        for tgt, pred in zip(self.ranked_truth, self.ranked_pred):
            mse_added = mean_squared_error(tgt, pred)
            p = self.perts_order[counter]
            if p not in self.each_perturbation_eval:
                self.each_perturbation_eval[p] = {}
            norm = mean_squared_error(tgt, np.zeros_like(tgt))
            self.each_perturbation_eval[p][f"norm_{self.current_k}"] = norm
            all_norms.append(norm)
            all_mses.append(mse_added)
            counter += 1

        all_mses = np.array(all_mses)
        all_norms = np.array(all_norms)
        q = np.quantile(all_norms, 0.1)
        new_mses = all_mses / (all_norms + q)
        for i in range(new_mses.shape[0]):
            p = self.perts_order[i]
            self.each_perturbation_eval[p][f"pnmse_{self.current_k}"] = new_mses[i]
        return np.mean(new_mses)

    def norm_error_unionde(self) -> float:
        """Return mean absolute error between truth/prediction norms (union DE)."""
        all_errors = []
        counter = 0
        for tgt, pred in zip(self.ranked_truth_union, self.ranked_pred_union):
            tgt_norm = np.linalg.norm(tgt)
            pred_norm = np.linalg.norm(pred)
            abs_error = abs(tgt_norm - pred_norm)
            all_errors.append(abs_error)
            p = self.perts_order_union[counter]
            self.each_perturbation_eval[p][
                f"norm_abserror_unionde_{self.current_k}"
            ] = abs_error
            counter += 1
        return np.mean(all_errors)

    def norm_rel_error_unionde(self) -> float:
        """Return mean relative norm error (union DE)."""
        all_errors = []
        counter = 0
        for tgt, pred in zip(self.ranked_truth_union, self.ranked_pred_union):
            tgt_norm = np.linalg.norm(tgt)
            pred_norm = np.linalg.norm(pred)
            abs_error = abs(tgt_norm - pred_norm)
            if tgt_norm > 0:
                abs_error /= tgt_norm
            all_errors.append(abs_error)
            p = self.perts_order_union[counter]
            self.each_perturbation_eval[p][
                f"norm_relabserror_unionde_{self.current_k}"
            ] = abs_error
            counter += 1
        return np.mean(all_errors)

    def norm_normalized_mse_topk_unionde(self) -> float:
        """Return quantile-normalised MSE over the union top-k DE genes."""
        counter = 0
        all_norms, all_mses = [], []
        for tgt, pred in zip(self.ranked_truth_union, self.ranked_pred_union):
            mse_added = mean_squared_error(tgt, pred)
            p = self.perts_order_union[counter]
            if p not in self.each_perturbation_eval:
                self.each_perturbation_eval[p] = {}
            norm = mean_squared_error(tgt, np.zeros_like(tgt))
            self.each_perturbation_eval[p][f"norm_union_{self.current_k}"] = norm
            all_norms.append(norm)
            all_mses.append(mse_added)
            counter += 1

        all_mses = np.array(all_mses)
        all_norms = np.array(all_norms)
        q = np.quantile(all_norms, 0.1)
        new_mses = all_mses / (all_norms + q)
        for i in range(new_mses.shape[0]):
            p = self.perts_order_union[i]
            self.each_perturbation_eval[p][f"pnmse_union_{self.current_k}"] = new_mses[
                i
            ]
        return np.mean(new_mses)

    def avg_pearson_topk_de(self) -> float:
        """Return mean Pearson correlation over the top-k DE genes."""
        all_cor = []
        counter = 0
        for tgt, pred in zip(self.ranked_truth, self.ranked_pred):
            all_cor.append(pearsonr(tgt, pred)[0])
            p = self.perts_order[counter]
            self.each_perturbation_eval[p][f"pearson_cor_{self.current_k}"] = all_cor[
                -1
            ]
            counter += 1
        return np.mean(all_cor)

    def avg_pearson_topk_unionde(self) -> float:
        """Return mean Pearson correlation over the union top-k DE genes."""
        all_cor = []
        counter = 0
        for tgt, pred in zip(self.ranked_truth_union, self.ranked_pred_union):
            all_cor.append(pearsonr(tgt, pred)[0])
            p = self.perts_order_union[counter]
            self.each_perturbation_eval[p][f"pearson_cor_union_{self.current_k}"] = (
                all_cor[-1]
            )
            counter += 1
        return np.mean(all_cor)

    def avg_cossim_topk_de_ntcmean(self) -> float:
        """Return mean cosine similarity over top-k DE genes (NTC-mean reference)."""
        all_cos = []
        counter = 0
        for tgt, pred in zip(self.ranked_truth, self.ranked_pred):
            p = self.perts_order[counter]
            single_cos = 1 - cosine(tgt, pred)
            self.each_perturbation_eval[p][f"cossim_ntcmean_{self.current_k}"] = (
                single_cos
            )
            all_cos.append(single_cos)
            counter += 1
        return np.mean(all_cos)

    def avg_cossim_topk_unionde_ntcmean(self) -> float:
        """Return mean cosine similarity over union top-k DE genes (NTC-mean ref)."""
        all_cos = []
        counter = 0
        for tgt, pred in zip(self.ranked_truth_union, self.ranked_pred_union):
            single_cos = 1 - cosine(tgt, pred)
            p = self.perts_order_union[counter]
            self.each_perturbation_eval[p][
                f"cossim_ntcmean_unionde_{self.current_k}"
            ] = single_cos
            all_cos.append(single_cos)
            counter += 1
        return np.mean(all_cos)

    def avg_cossim_topk_de(self) -> float:
        """Return mean mean-centred cosine similarity over top-k DE genes."""
        all_cos = []
        counter = 0
        mean_vec = self.pert_mean.mean(0)
        for tgt, pred in zip(self.ranked_truth, self.ranked_pred):
            p = self.perts_order[counter]
            deg = self.feature_genes[counter]
            mean_vec_deg = mean_vec[deg].values
            tgt = tgt - mean_vec_deg
            pred = pred - mean_vec_deg
            single_cos = 1 - cosine(tgt, pred)
            self.each_perturbation_eval[p][f"cossim_{self.current_k}"] = single_cos
            all_cos.append(single_cos)
            counter += 1
        return np.mean(all_cos)

    def avg_cossim_topk_unionde(self) -> float:
        """Return mean mean-centred cosine similarity over union top-k DE genes."""
        all_cos = []
        counter = 0
        mean_vec = self.pert_mean.mean(0)
        for tgt, pred in zip(self.ranked_truth_union, self.ranked_pred_union):
            mean_vec_deg = mean_vec.loc[self.deg_union].values
            tgt = tgt - mean_vec_deg
            pred = pred - mean_vec_deg
            single_cos = 1 - cosine(tgt, pred)
            p = self.perts_order_union[counter]
            self.each_perturbation_eval[p][f"cossim_unionde_{self.current_k}"] = (
                single_cos
            )
            all_cos.append(single_cos)
            counter += 1
        return np.mean(all_cos)

    def perturb_geometric_preprocess(
        self,
        use_pca: bool = True,
        n_components: int = 100,
    ) -> np.ndarray:
        """Build the perturbation embedding matrix (optionally PCA-reduced)."""
        if not self.only_embedding:
            deg_order = self.unfiltered_results[0].columns.values
            self.perts_order = np.array([r.index.name for r in self.unfiltered_results])
            tgt = np.array(
                [
                    r.loc[:, deg_order].loc["tgt", :].values
                    for r in self.unfiltered_results
                ]
            )
            pred = np.array(
                [
                    r.loc[:, deg_order].loc["pred", :].values
                    for r in self.unfiltered_results
                ]
            )
            train_pred = np.array(
                [
                    r.loc[:, deg_order].loc["pred", :].values
                    for r in self.train_unfiltered_results
                ]
            )
            train_tgt = np.array(
                [
                    r.loc[:, deg_order].loc["tgt", :].values
                    for r in self.train_unfiltered_results
                ]
            )
            if train_pred.shape[0] != 0:
                pred = np.concatenate([pred, train_pred], axis=0)
                tgt = np.concatenate([tgt, train_tgt], axis=0)
            self.train_pert_labels = [
                r.index.name for r in self.train_unfiltered_results
            ]
        else:
            pred, tgt = self.unfiltered_results
            self.perts_order = pred.index.values.ravel()
            pred = pred.values
            tgt = tgt.values

        self.tgt_pseudobulk = tgt
        self.pred_pseudobulk = pred

        if use_pca:
            n_components = min(n_components, *tgt.shape)
            if not self.only_embedding:
                pca = PCA(n_components=n_components, random_state=0)
                tgt = pca.fit_transform(tgt)
                normalizer = SpheringTransform(
                    tgt, reg_param=0.5, reg_trace=True, gpu=False, oas=False
                )
                tgt = normalizer.normalize(tgt)
                pred_pca = PCA(n_components=n_components, random_state=0)
                pred = pred_pca.fit_transform(pred)
                pred_normalizer = SpheringTransform(
                    pred, reg_param=0.5, reg_trace=True, gpu=False, oas=False
                )
                pred = pred_normalizer.normalize(pred)
                self.pca = pca
                self.sphering_transform = normalizer
            else:
                if not self.both_embedding:
                    pca = PCA(n_components=n_components, random_state=0)
                    tgt = pca.fit_transform(tgt)
                    normalizer = SpheringTransform(
                        tgt, reg_param=0.5, reg_trace=True, gpu=False, oas=False
                    )
                    tgt = normalizer.normalize(tgt)
                    self.pca = pca
                    self.sphering_transform = normalizer

        self.tgt_geom_preped = tgt
        self.pred_geom_preped = pred
        return tgt, pred

    def phenocopy_virtual_screen(
        self,
        metric="cosine",
        mads: list[int] | None = None,
    ) -> float:
        """Return phenocopy virtual-screen recall over the MAD thresholds."""
        del metric
        if mads is None:
            mads = list(range(1, 10))
        if not self.only_embedding:
            nperturbations_tested = len(self.unfiltered_results)
        else:
            nperturbations_tested = self.unfiltered_results[0].shape[0] - len(
                self.train_perturbation_labels
            )

        tgt, pred = self.tgt_geom_preped, self.pred_geom_preped
        tgt_cos_mat = cosine_similarity(tgt)
        pred_cos_mat = cosine_similarity(pred)

        self.all_neighbors = {}
        eval_metric = {}
        recall_ks = [5, 10, 20, 50, 100]
        for m in mads:
            self.all_neighbors[m] = {}
            all_auc = []
            all_auc_global = []
            all_cos = tgt_cos_mat[
                np.arange(nperturbations_tested, tgt_cos_mat.shape[0]), :
            ]
            all_cos = all_cos.ravel()
            all_median = np.median(all_cos)
            all_mad = median_abs_deviation(all_cos)

            for i, tp in enumerate(
                np.arange(nperturbations_tested, tgt_cos_mat.shape[0])
            ):
                p = self.train_perturbation_labels[i]
                tgt_cos_vec = tgt_cos_mat[tp, :]
                pred_cos_vec = pred_cos_mat[tp, :]
                median_cos = np.median(tgt_cos_vec)
                cos_mad = median_abs_deviation(tgt_cos_vec)
                binary_vec = tgt_cos_vec > median_cos + m * cos_mad
                binary_vec_global = tgt_cos_vec > all_median + m * all_mad
                binary_vec = binary_vec[:nperturbations_tested]
                binary_vec_global = binary_vec_global[:nperturbations_tested]
                pred_cos_vec = pred_cos_vec[:nperturbations_tested]
                if len(np.unique(binary_vec)) > 1:
                    auc = roc_auc_score(binary_vec, pred_cos_vec)
                    all_auc.append(auc)
                    if p not in self.each_perturbation_eval:
                        self.each_perturbation_eval[p] = {}
                    self.each_perturbation_eval[p][f"phenocopy_auroc_local_mad_{m}"] = (
                        all_auc[-1]
                    )
                    if len(np.unique(binary_vec_global)) > 1:
                        auc_global = roc_auc_score(binary_vec_global, pred_cos_vec)
                        all_auc_global.append(auc_global)
                        self.each_perturbation_eval[p][
                            f"phenocopy_auroc_global_mad_{m}"
                        ] = all_auc_global[-1]

            eval_metric[f"phenocopy_auroc_local_mad_{m}"] = np.mean(all_auc)
            if len(all_auc_global) > 0:
                eval_metric[f"phenocopy_auroc_global_mad_{m}"] = np.mean(all_auc_global)

        for k in recall_ks:
            all_recall = []
            for i, tp in enumerate(
                np.arange(nperturbations_tested, tgt_cos_mat.shape[0])
            ):
                p = self.train_perturbation_labels[i]
                tgt_cos_vec = tgt_cos_mat[tp, :][:nperturbations_tested]
                pred_cos_vec = pred_cos_mat[tp, :][:nperturbations_tested]
                tgt_topk = np.argsort(tgt_cos_vec)[-k:]
                pred_topk = np.argsort(pred_cos_vec)[-k:]
                recall = len(set(tgt_topk).intersection(set(pred_topk))) / len(tgt_topk)
                all_recall.append(recall)
                if p in self.each_perturbation_eval:
                    self.each_perturbation_eval[p][f"phenocopy_recall_{k}"] = (
                        all_recall[-1]
                    )
            eval_metric[f"phenocopy_recall_{k}"] = np.mean(all_recall)
        return eval_metric

    def similarity_knn(
        self,
        n_neighbors=10,
        metric="cosine",
    ) -> float:
        """Return the k-NN similarity recall over perturbation embeddings."""
        if not self.only_embedding:
            nperturbations_tested = len(self.unfiltered_results)
        else:
            nperturbations_tested = self.unfiltered_results[0].shape[0] - len(
                self.train_perturbation_labels
            )

        tgt, pred = self.tgt_geom_preped, self.pred_geom_preped
        n_neighbors = min(n_neighbors, tgt.shape[0] - 2)

        tgt_knn = kneighbors_graph(
            tgt,
            metric=metric,
            n_neighbors=(n_neighbors + 1),
            mode="connectivity",
        ).toarray()
        pred_knn = kneighbors_graph(
            pred,
            metric=metric,
            n_neighbors=(n_neighbors + 1),
            mode="connectivity",
        ).toarray()
        tgt_knn = tgt_knn[:nperturbations_tested, :]
        pred_knn = pred_knn[:nperturbations_tested, :]

        all_ap_score, all_auroc, all_recall, all_partial_auroc = [], [], [], []
        n_valid_perturbations = 0
        for i in range(tgt_knn.shape[0]):
            tgtk = np.delete(tgt_knn[i, :].astype(int), i)
            predk = np.delete(pred_knn[i, :].astype(int), i)
            if len(np.unique(tgtk)) > 1:
                all_partial_auroc.append(roc_auc_score(tgtk, predk, max_fpr=0.05))
                all_auroc.append(roc_auc_score(tgtk, predk))
                all_ap_score.append(average_precision_score(tgtk, predk))
                all_recall.append(recall_score(tgtk, predk))
                n_valid_perturbations += 1
                p = self.perts_order[i]
                if p not in self.each_perturbation_eval:
                    self.each_perturbation_eval[p] = {}
                self.each_perturbation_eval[p][f"geom_avgp_{self.current_k}"] = (
                    all_ap_score[-1]
                )
                self.each_perturbation_eval[p][f"geom_recall_{self.current_k}"] = (
                    all_recall[-1]
                )
                self.each_perturbation_eval[p][
                    f"geom_partial_auroc_{self.current_k}"
                ] = all_partial_auroc[-1]

        if len(all_ap_score) == 0:
            all_ap_score = [0]
            all_auroc = [0]
            all_recall = [0]
            all_partial_auroc = [0]

        return {
            "geom_similarity_knn_auroc": np.mean(all_auroc),
            "geom_similarity_knn_avgp": np.mean(all_ap_score),
            "geom_similarity_knn_recall": np.mean(all_recall),
            "geom_similarity_partial_auroc": np.mean(all_partial_auroc),
            "geom_similarity_knn_nperturbations_test": n_valid_perturbations,
        }

    def virtual_screen(
        self,
        k=10,
        n_pcs=50,
        n_neighbors=10,
        resolution=0.5,
    ):
        """Return virtual-screen geneset recovery against known genesets."""
        del n_pcs, n_neighbors, resolution
        if os.path.isfile(self.geneset_file):
            with open(self.geneset_file, encoding="utf-8") as f:
                genesets = json.load(f)
        else:
            return {}

        all_unfiltered_results = self.unfiltered_results + self.train_unfiltered_results
        pseudobulk_gt = np.array(
            [
                r.loc["tgt", all_unfiltered_results[0].columns].values.ravel()
                for r in all_unfiltered_results
            ]
        )
        pert_names = np.array([r.index.name for r in all_unfiltered_results])
        pseudobulk_pred = np.array(
            [
                r.loc["pred", all_unfiltered_results[0].columns].values.ravel()
                for r in all_unfiltered_results
            ]
        )

        pseudobulk_gt = pd.DataFrame(
            pseudobulk_gt,
            columns=all_unfiltered_results[0].columns,
            index=pert_names,
        )
        adata_gt = sc.AnnData(pseudobulk_gt)
        pseudobulk_pred = pd.DataFrame(
            pseudobulk_pred,
            columns=all_unfiltered_results[0].columns,
            index=pert_names,
        )
        adata_pred = sc.AnnData(pseudobulk_pred)
        test_pert_names = np.array([r.index.name for r in self.unfiltered_results])
        if len(test_pert_names) <= k:
            return {}

        if not hasattr(self, "ground_truth_virtual_screen_perts"):
            self.ground_truth_virtual_screen_perts = {}
        self.ground_truth_virtual_screen_perts[k] = {}
        scores = {}
        for group, genes in genesets.items():
            genes = np.array(genes)[np.isin(genes, adata_pred.var.index)]
            sc.tl.score_genes(adata_gt, genes, score_name=f"geneset_{group}")
            sc.tl.score_genes(adata_pred, genes, score_name=f"geneset_{group}")
            vals, pred_scores, gt_scores, pos_neg_perturbations = (
                get_virtual_screen_scores(
                    adata_pred, adata_gt, k, f"geneset_{group}", test_pert_names
                )
            )
            self.ground_truth_virtual_screen_perts[k][group] = pos_neg_perturbations
            self.each_perturbation_eval[f"virtual_screen_scores_{group}"] = pred_scores
            self.each_perturbation_eval[f"gt_virtual_screen_scores_{group}"] = gt_scores
            for s, val in vals.items():
                scores["genesets_" + group + "_" + s] = val
        return scores
