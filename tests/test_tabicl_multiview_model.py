import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _load_tabicl_multiview_module():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "ops_multi_modal"
        / "models"
        / "transcriptomics"
        / "tabicl_multiview.py"
    )
    spec = importlib.util.spec_from_file_location(
        "opsmm_tabicl_multiview_model", str(module_path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load tabicl_multiview.py for tests.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_split_labels_for_modality_filters_to_available_labels() -> None:
    mod = _load_tabicl_multiview_module()
    fold_splits = {
        "train": ["A", "B", "C"],
        "val": ["D", "E"],
        "test": ["F", "G"],
    }
    filtered = mod._split_labels_for_modality(
        split_labels=fold_splits,
        available_labels={"A", "C", "E", "F"},
        control_label="NTC",
    )
    assert filtered["train"] == ["A", "C"]
    assert filtered["val"] == ["E"]
    assert filtered["test"] == ["F"]


def test_fuse_global_split_handles_missing_modalities() -> None:
    mod = _load_tabicl_multiview_module()
    gene_index = {"A": 0, "B": 1, "C": 2}
    gene_matrix = np.asarray(
        [
            [10.0, 11.0],
            [20.0, 21.0],
            [30.0, 31.0],
        ],
        dtype=np.float32,
    )
    per_modality = {
        "m1": {
            "val": {
                "perturbations": ["A", "B"],
                "mean_predictions": np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                "variance_predictions": np.asarray([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32),
            }
        },
        "m2": {
            "val": {
                "perturbations": ["B", "C"],
                "mean_predictions": np.asarray([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32),
                "variance_predictions": np.asarray([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32),
            }
        },
    }
    calibration = {
        "m1": {"rank_weight": 0.25, "calibration": 1.0},
        "m2": {"rank_weight": 0.75, "calibration": 1.0},
    }

    fused = mod._fuse_uncertainty_weighted_split(
        per_modality=per_modality,
        split_name="val",
        gene_index=gene_index,
        gene_matrix=gene_matrix,
        prediction_key="mean_predictions",
        calibration=calibration,
        epsilon=1e-8,
        weighting_mode="global",
    )
    assert fused["perturbations"] == ["A", "B", "C"]
    np.testing.assert_allclose(
        fused["predictions"],
        np.asarray(
            [
                [1.0, 2.0],    # A only from m1
                [4.5, 5.5],    # B weighted by global rank weights (0.25, 0.75)
                [7.0, 8.0],    # C only from m2
            ],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(fused["n_modalities_used"], np.asarray([1, 2, 1], dtype=np.int64))


def test_fuse_variance_modulated_changes_weights_per_sample() -> None:
    mod = _load_tabicl_multiview_module()
    gene_index = {"B": 0}
    gene_matrix = np.asarray([[10.0, 11.0]], dtype=np.float32)
    per_modality = {
        "m1": {
            "val": {
                "perturbations": ["B"],
                "mean_predictions": np.asarray([[1.0, 2.0]], dtype=np.float32),
                "variance_predictions": np.asarray([[0.1, 0.1]], dtype=np.float32),
            }
        },
        "m2": {
            "val": {
                "perturbations": ["B"],
                "mean_predictions": np.asarray([[5.0, 6.0]], dtype=np.float32),
                "variance_predictions": np.asarray([[1.0, 1.0]], dtype=np.float32),
            }
        },
    }
    calibration = {
        "m1": {"rank_weight": 0.5, "calibration": 1.0},
        "m2": {"rank_weight": 0.5, "calibration": 1.0},
    }
    fused = mod._fuse_uncertainty_weighted_split(
        per_modality=per_modality,
        split_name="val",
        gene_index=gene_index,
        gene_matrix=gene_matrix,
        prediction_key="mean_predictions",
        calibration=calibration,
        epsilon=1e-8,
        weighting_mode="variance_modulated",
    )
    # Lower uncertainty in m1 should upweight m1 relative to m2.
    pred = fused["predictions"][0]
    assert float(pred[0]) < 3.0
    assert float(pred[1]) < 4.0


def test_tabicl_multiview_default_fusion_weighting_mode_is_global() -> None:
    mod = _load_tabicl_multiview_module()
    model = mod.TabICLMultiviewModel(modality_pickle_paths={"m": "/tmp/fake.pkl"})
    assert model.fusion_weighting_mode == "global"


def test_tabicl_multiview_invalid_fusion_weighting_mode_raises() -> None:
    mod = _load_tabicl_multiview_module()
    with pytest.raises(ValueError, match="fusion_weighting_mode must be one of"):
        mod.TabICLMultiviewModel(
            modality_pickle_paths={"m": "/tmp/fake.pkl"},
            fusion_weighting_mode="not-a-mode",
        )


def test_validate_split_disjointness_raises_on_overlap() -> None:
    mod = _load_tabicl_multiview_module()
    with pytest.raises(ValueError, match="Detected overlap across train/val/test"):
        mod._validate_split_disjointness(
            fold_splits={
                "train": ["A", "B"],
                "val": ["B", "C"],
                "test": ["D"],
            },
            strict=True,
        )


def test_validate_eval_payload_raises_on_train_leakage() -> None:
    mod = _load_tabicl_multiview_module()
    payload = {
        "perturbations": ["P1", "P2"],
        "predictions": np.zeros((2, 3), dtype=np.float32),
        "true_values": np.zeros((2, 3), dtype=np.float32),
    }
    with pytest.raises(ValueError, match="contains training perturbations"):
        mod._validate_eval_payload(
            split_name="val",
            split_payload=payload,
            fold_split_labels={"P1", "P2"},
            train_labels={"P2"},
            strict=True,
        )


def test_fit_single_modality_predicts_val_test_only() -> None:
    mod = _load_tabicl_multiview_module()

    class _FakeRegressor:
        def fit(self, x: np.ndarray, y: np.ndarray) -> None:
            del x
            self._bias = float(np.mean(y))

        def predict(
            self,
            x: np.ndarray,
            output_type: str = "mean",
        ) -> np.ndarray:
            if isinstance(output_type, list):
                return {key: self.predict(x, output_type=key) for key in output_type}
            n = x.shape[0]
            base = np.full((n,), self._bias, dtype=np.float32)
            if output_type == "mean":
                return base
            if output_type == "median":
                return base
            if output_type == "variance":
                return np.full((n,), 0.1, dtype=np.float32)
            raise ValueError(f"unsupported output_type: {output_type}")

    model = mod.TabICLMultiviewModel(
        x_pca_n_components=2,
        y_pca_n_components=2,
        modality_pickle_paths={"m": "/tmp/fake.pkl"},
    )
    original_regressor = mod.TabICLRegressor
    mod.TabICLRegressor = _FakeRegressor
    try:
        out = model._fit_single_modality(
            modality_name="m",
            feature_map={
                "A": np.asarray([1.0, 0.0], dtype=np.float32),
                "B": np.asarray([0.0, 1.0], dtype=np.float32),
                "C": np.asarray([1.0, 1.0], dtype=np.float32),
                "D": np.asarray([2.0, 1.0], dtype=np.float32),
            },
            fold_splits={"train": ["A", "B"], "val": ["C"], "test": ["D"]},
            gene_index={"A": 0, "B": 1, "C": 2, "D": 3},
            gene_matrix=np.asarray(
                [
                    [1.0, 2.0, 3.0],
                    [2.0, 3.0, 4.0],
                    [3.0, 4.0, 5.0],
                    [4.0, 5.0, 6.0],
                ],
                dtype=np.float32,
            ),
        )
    finally:
        mod.TabICLRegressor = original_regressor

    assert set(out["split_tables"].keys()) == {"val", "test"}
    assert out["split_counts"] == {"train": 2, "val": 1, "test": 1}


def test_fit_single_modality_x_pca_padding_metadata() -> None:
    mod = _load_tabicl_multiview_module()

    class _FakeRegressor:
        def fit(self, x: np.ndarray, y: np.ndarray) -> None:
            del y
            self._n_features = int(x.shape[1])

        def predict(
            self,
            x: np.ndarray,
            output_type: str = "mean",
        ) -> np.ndarray:
            if isinstance(output_type, list):
                return {key: self.predict(x, output_type=key) for key in output_type}
            n = x.shape[0]
            base = np.full((n,), float(self._n_features), dtype=np.float32)
            if output_type == "mean":
                return base
            if output_type == "median":
                return base
            if output_type == "variance":
                return np.full((n,), 0.1, dtype=np.float32)
            raise ValueError(f"unsupported output_type: {output_type}")

    model = mod.TabICLMultiviewModel(
        x_pca_n_components=4,
        y_pca_n_components=2,
        modality_pickle_paths={"m": "/tmp/fake.pkl"},
    )
    original_regressor = mod.TabICLRegressor
    mod.TabICLRegressor = _FakeRegressor
    try:
        out = model._fit_single_modality(
            modality_name="m",
            feature_map={
                "A": np.asarray([1.0, 0.0], dtype=np.float32),
                "B": np.asarray([0.0, 1.0], dtype=np.float32),
                "C": np.asarray([1.0, 1.0], dtype=np.float32),
                "D": np.asarray([2.0, 1.0], dtype=np.float32),
            },
            fold_splits={"train": ["A", "B"], "val": ["C"], "test": ["D"]},
            gene_index={"A": 0, "B": 1, "C": 2, "D": 3},
            gene_matrix=np.asarray(
                [
                    [1.0, 2.0, 3.0],
                    [2.0, 3.0, 4.0],
                    [3.0, 4.0, 5.0],
                    [4.0, 5.0, 6.0],
                ],
                dtype=np.float32,
            ),
        )
    finally:
        mod.TabICLRegressor = original_regressor

    assert out["x_pca_requested_components"] == 4
    assert out["x_pca_effective_components"] == 2
    assert out["x_pca_padding_applied"] is True
    assert out["y_pca_requested_components"] == 2
    assert out["y_pca_effective_components"] == 2
