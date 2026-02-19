"""Unified evaluator for logistic regression and k-NN evaluation."""

from typing import Any, Dict, List, Optional, Union

import numpy as np
from sklearn.base import clone  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import accuracy_score, f1_score  # type: ignore[import-untyped]
from sklearn.model_selection import (  # type: ignore[import-untyped]
    StratifiedKFold,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier  # type: ignore[import-untyped]


class ClassifierEvaluator:
    """Unified evaluator with configurable sklearn classifiers.

    Parameters
    ----------
    task_type : str
        Type of evaluation task.
    target_variable : str
        Target variable name.
    metrics : List[str]
        Metrics to compute.
    seed : int
        Random seed.
    logistic_regression : LogisticRegression | None
        Pre-instantiated logistic regression model (via Hydra).
    knn : KNeighborsClassifier | None
        Pre-instantiated k-NN model (via Hydra).
    run_cv : bool
        Whether to run cross-validation.
    cv_folds : int
        Number of CV folds.
    stratified : bool
        Whether to use stratified CV.
    """

    def __init__(
        self,
        task_type: str = "classification",
        target_variable: str = "perturbation",
        metrics: Optional[List[str]] = None,
        seed: int = 42,
        logistic_regression: Optional[LogisticRegression] = None,
        knn: Optional[KNeighborsClassifier] = None,
        run_cv: bool = True,
        cv_folds: int = 5,
        stratified: bool = True,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.task_type = task_type
        self.target_variable = target_variable
        self.metrics = metrics or ["accuracy", "f1_macro"]
        self.seed = seed

        # Pre-instantiated models from Hydra config
        self.lr_model = logistic_regression
        self.knn_model = knn

        # CV settings
        self.run_cv = run_cv
        self.cv_folds = cv_folds
        self.stratified = stratified

    def evaluate_logistic_regression(
        self,
        train_representations: np.ndarray,
        train_labels: np.ndarray,
        test_representations: np.ndarray,
        test_labels: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate using logistic regression.

        Parameters
        ----------
        train_representations : np.ndarray
            Training representations. Shape: (n_train, embedding_dim)
        train_labels : np.ndarray
            Training labels. Shape: (n_train,)
        test_representations : np.ndarray
            Test representations. Shape: (n_test, embedding_dim)
        test_labels : np.ndarray
            Test labels. Shape: (n_test,)

        Returns
        -------
        Dict[str, float]
            Evaluation metrics.
        """
        if self.lr_model is None:
            return {}

        # Clone to avoid fitting the same instance multiple times
        model = clone(self.lr_model)
        model.set_params(random_state=self.seed)
        model.fit(train_representations, train_labels)

        # Predict on test set
        predictions = model.predict(test_representations)

        # Compute metrics
        metrics = self._compute_metrics(test_labels, predictions)
        return {"lr_" + key: val for key, val in metrics.items()}

    def evaluate_knn(
        self,
        train_representations: np.ndarray,
        train_labels: np.ndarray,
        test_representations: np.ndarray,
        test_labels: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate using k-NN.

        Parameters
        ----------
        train_representations : np.ndarray
            Training representations. Shape: (n_train, embedding_dim)
        train_labels : np.ndarray
            Training labels. Shape: (n_train,)
        test_representations : np.ndarray
            Test representations. Shape: (n_test, embedding_dim)
        test_labels : np.ndarray
            Test labels. Shape: (n_test,)

        Returns
        -------
        Dict[str, float]
            Evaluation metrics.
        """
        if self.knn_model is None:
            return {}

        # Clone to avoid fitting the same instance multiple times
        model = clone(self.knn_model)
        model.fit(train_representations, train_labels)

        # Predict on test set
        predictions = model.predict(test_representations)

        # Compute metrics
        metrics = self._compute_metrics(test_labels, predictions)
        return {"knn_" + key: val for key, val in metrics.items()}

    def evaluate_all(
        self,
        train_representations: np.ndarray,
        train_labels: np.ndarray,
        test_representations: np.ndarray,
        test_labels: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate using all configured classifiers.

        Parameters
        ----------
        train_representations : np.ndarray
            Training representations.
        train_labels : np.ndarray
            Training labels.
        test_representations : np.ndarray
            Test representations.
        test_labels : np.ndarray
            Test labels.

        Returns
        -------
        Dict[str, float]
            Combined evaluation metrics from all methods.
        """
        results: Dict[str, float] = {}

        # Logistic regression
        if self.lr_model is not None:
            lr_results = self.evaluate_logistic_regression(
                train_representations, train_labels, test_representations, test_labels
            )
            results.update(lr_results)

        # k-NN
        if self.knn_model is not None:
            knn_results = self.evaluate_knn(
                train_representations, train_labels, test_representations, test_labels
            )
            results.update(knn_results)

        return results

    def cross_validate(
        self,
        representations: np.ndarray,
        labels: np.ndarray,
        method: str = "logistic_regression",
    ) -> Dict[str, Any]:
        """Perform cross-validation.

        Parameters
        ----------
        representations : np.ndarray
            Representations. Shape: (n_samples, embedding_dim)
        labels : np.ndarray
            Labels. Shape: (n_samples,)
        method : str, default='logistic_regression'
            Method to use: 'logistic_regression' or 'knn'

        Returns
        -------
        Dict[str, Any]
            CV results with mean and std of metrics.
        """
        if not self.run_cv:
            return {}

        # Select model
        if method == "logistic_regression":
            if self.lr_model is None:
                return {}
            model = clone(self.lr_model)
            model.set_params(random_state=self.seed)
        elif method == "knn":
            if self.knn_model is None:
                return {}
            model = clone(self.knn_model)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Setup CV
        cv: Union[StratifiedKFold, int]
        if self.stratified:
            cv = StratifiedKFold(
                n_splits=self.cv_folds, shuffle=True, random_state=self.seed
            )
        else:
            cv = self.cv_folds

        # Define scoring
        scoring = {
            "accuracy": "accuracy",
            "f1_macro": "f1_macro",
            "f1_weighted": "f1_weighted",
        }

        # Perform CV
        cv_results = cross_validate(
            model,
            representations,
            labels,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
        )

        # Aggregate results
        results: Dict[str, Any] = {}
        for metric_name in scoring.keys():
            scores = cv_results[f"test_{metric_name}"]
            results[f"{method}_cv_mean_{metric_name}"] = float(np.mean(scores))
            results[f"{method}_cv_std_{metric_name}"] = float(np.std(scores))

        return results

    def _compute_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Compute classification metrics.

        Parameters
        ----------
        y_true : np.ndarray
            True labels.
        y_pred : np.ndarray
            Predicted labels.

        Returns
        -------
        Dict[str, float]
            Computed metrics.
        """
        metrics: Dict[str, float] = {}

        if "accuracy" in self.metrics:
            metrics["accuracy"] = float(accuracy_score(y_true, y_pred))

        if "f1_macro" in self.metrics:
            metrics["f1_macro"] = float(
                f1_score(y_true, y_pred, average="macro", zero_division=0)
            )

        if "f1_weighted" in self.metrics:
            metrics["f1_weighted"] = float(
                f1_score(y_true, y_pred, average="weighted", zero_division=0)
            )

        return metrics


# Backward-compat alias for existing Hydra targets/imports.
Evaluator = ClassifierEvaluator
