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
                "mean_predictions": np.asarray(
                    [[1.0, 2.0], [3.0, 4.0]], dtype=np.float32
                ),
                "variance_predictions": np.asarray(
                    [[0.5, 0.5], [0.5, 0.5]], dtype=np.float32
                ),
            }
        },
        "m2": {
            "val": {
                "perturbations": ["B", "C"],
                "mean_predictions": np.asarray(
                    [[5.0, 6.0], [7.0, 8.0]], dtype=np.float32
                ),
                "variance_predictions": np.asarray(
                    [[0.5, 0.5], [0.5, 0.5]], dtype=np.float32
                ),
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
                [1.0, 2.0],  # A only from m1
                [4.5, 5.5],  # B weighted by global rank weights (0.25, 0.75)
                [7.0, 8.0],  # C only from m2
            ],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        fused["n_modalities_used"], np.asarray([1, 2, 1], dtype=np.int64)
    )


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


def test_fuse_equal_weight_split_handles_missing_modalities() -> None:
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
                "mean_predictions": np.asarray(
                    [[1.0, 2.0], [3.0, 4.0]], dtype=np.float32
                ),
                "variance_predictions": np.asarray(
                    [[0.5, 0.5], [0.5, 0.5]], dtype=np.float32
                ),
            }
        },
        "m2": {
            "val": {
                "perturbations": ["B", "C"],
                "mean_predictions": np.asarray(
                    [[5.0, 6.0], [7.0, 8.0]], dtype=np.float32
                ),
                "variance_predictions": np.asarray(
                    [[0.5, 0.5], [0.5, 0.5]], dtype=np.float32
                ),
            }
        },
    }
    fused = mod._fuse_equal_weight_split(
        per_modality=per_modality,
        split_name="val",
        gene_index=gene_index,
        gene_matrix=gene_matrix,
        prediction_key="mean_predictions",
    )
    assert fused["perturbations"] == ["A", "B", "C"]
    np.testing.assert_allclose(
        fused["predictions"],
        np.asarray(
            [
                [1.0, 2.0],  # A only from m1
                [4.0, 5.0],  # B equal average of m1 and m2
                [7.0, 8.0],  # C only from m2
            ],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        fused["n_modalities_used"], np.asarray([1, 2, 1], dtype=np.int64)
    )


def test_tabicl_multiview_default_fusion_weighting_mode_is_none() -> None:
    mod = _load_tabicl_multiview_module()
    model = mod.TabICLMultiviewModel(modality_pickle_paths={"m": "/tmp/fake.pkl"})
    assert model.fusion_weighting_mode == "none"


def test_tabicl_multiview_valid_fusion_weighting_modes() -> None:
    mod = _load_tabicl_multiview_module()
    for mode in (
        "none",
        "global",
        "variance_modulated",
        "ridge_stacking",
        "lasso_stacking",
    ):
        model = mod.TabICLMultiviewModel(
            modality_pickle_paths={"m": "/tmp/fake.pkl"},
            fusion_weighting_mode=mode,
        )
        assert model.fusion_weighting_mode == mode


def test_tabicl_multiview_stacking_alpha_default_and_custom() -> None:
    mod = _load_tabicl_multiview_module()
    # Default alpha
    model_default = mod.TabICLMultiviewModel(
        modality_pickle_paths={"m": "/tmp/fake.pkl"},
        fusion_weighting_mode="ridge_stacking",
    )
    assert model_default.stacking_alpha == 1.0

    # Custom alpha
    model_custom = mod.TabICLMultiviewModel(
        modality_pickle_paths={"m": "/tmp/fake.pkl"},
        fusion_weighting_mode="lasso_stacking",
        stacking_alpha=0.1,
    )
    assert model_custom.stacking_alpha == 0.1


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
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def fit(self, x: np.ndarray, y: np.ndarray, kv_cache: bool = False) -> None:
            del x
            del kv_cache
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
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def fit(self, x: np.ndarray, y: np.ndarray, kv_cache: bool = False) -> None:
            del y
            del kv_cache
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


def test_learn_stacking_weights_ridge() -> None:
    mod = _load_tabicl_multiview_module()
    n_pca = 4
    per_modality = {
        "m1": {
            "val": {
                "perturbations": ["A", "B"],
                "mean_pca": np.asarray(
                    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32
                ),
                "variance_pca": np.ones((2, n_pca), dtype=np.float32) * 0.1,
                "true_pca": np.asarray(
                    [[0.8, 0.2, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0]], dtype=np.float32
                ),
            }
        },
        "m2": {
            "val": {
                "perturbations": ["A", "B"],
                "mean_pca": np.asarray(
                    [[0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]], dtype=np.float32
                ),
                "variance_pca": np.ones((2, n_pca), dtype=np.float32) * 0.1,
                "true_pca": np.asarray(
                    [[0.8, 0.2, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0]], dtype=np.float32
                ),
            }
        },
    }
    weights, modality_order = mod._learn_stacking_weights(
        per_modality=per_modality,
        split_name="val",
        alpha=1.0,
        method="ridge",
    )
    assert weights.shape == (2,)
    assert modality_order == ["m1", "m2"]
    assert np.all(np.isfinite(weights))


def test_learn_stacking_weights_lasso() -> None:
    mod = _load_tabicl_multiview_module()
    n_pca = 4
    per_modality = {
        "m1": {
            "val": {
                "perturbations": ["A", "B"],
                "mean_pca": np.asarray(
                    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32
                ),
                "variance_pca": np.ones((2, n_pca), dtype=np.float32) * 0.1,
                "true_pca": np.asarray(
                    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32
                ),
            }
        },
        "m2": {
            "val": {
                "perturbations": ["A", "B"],
                "mean_pca": np.asarray(
                    [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32
                ),
                "variance_pca": np.ones((2, n_pca), dtype=np.float32) * 0.1,
                "true_pca": np.asarray(
                    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32
                ),
            }
        },
    }
    weights, modality_order = mod._learn_stacking_weights(
        per_modality=per_modality,
        split_name="val",
        alpha=0.01,
        method="lasso",
    )
    assert weights.shape == (2,)
    # m1 should have higher weight since it matches the target
    assert weights[0] >= weights[1]


def test_learn_stacking_weights_no_common_perts_returns_uniform() -> None:
    mod = _load_tabicl_multiview_module()
    n_pca = 2
    per_modality = {
        "m1": {
            "val": {
                "perturbations": ["A"],
                "mean_pca": np.asarray([[1.0, 0.0]], dtype=np.float32),
                "variance_pca": np.ones((1, n_pca), dtype=np.float32),
                "true_pca": np.asarray([[1.0, 0.0]], dtype=np.float32),
            }
        },
        "m2": {
            "val": {
                "perturbations": ["B"],
                "mean_pca": np.asarray([[0.0, 1.0]], dtype=np.float32),
                "variance_pca": np.ones((1, n_pca), dtype=np.float32),
                "true_pca": np.asarray([[0.0, 1.0]], dtype=np.float32),
            }
        },
    }
    weights, modality_order = mod._learn_stacking_weights(
        per_modality=per_modality,
        split_name="val",
        alpha=1.0,
        method="ridge",
    )
    # Should return uniform weights since no common perturbations
    np.testing.assert_allclose(weights, np.asarray([0.5, 0.5], dtype=np.float32))


def test_fuse_stacking_split_applies_weights() -> None:
    mod = _load_tabicl_multiview_module()
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    n_pca = 2
    n_genes = 4

    # Create mock PCA and scaler
    gene_pca = PCA(n_components=n_pca)
    gene_scaler = StandardScaler()
    # Fit on dummy data
    np.random.seed(42)
    dummy_genes = np.random.randn(10, n_genes).astype(np.float32)
    scaled = gene_scaler.fit_transform(dummy_genes)
    gene_pca.fit(scaled)

    gene_index = {"A": 0, "B": 1}
    gene_matrix = np.asarray(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
    )

    per_modality = {
        "m1": {
            "val": {
                "perturbations": ["A", "B"],
                "mean_pca": np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
                "variance_pca": np.ones((2, n_pca), dtype=np.float32) * 0.1,
            }
        },
        "m2": {
            "val": {
                "perturbations": ["A", "B"],
                "mean_pca": np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
                "variance_pca": np.ones((2, n_pca), dtype=np.float32) * 0.2,
            }
        },
    }

    weights = np.asarray([0.7, 0.3], dtype=np.float32)
    modality_order = ["m1", "m2"]

    fused = mod._fuse_stacking_split(
        per_modality=per_modality,
        split_name="val",
        gene_index=gene_index,
        gene_matrix=gene_matrix,
        weights=weights,
        modality_order=modality_order,
        reference_gene_pca=gene_pca,
        reference_gene_scaler=gene_scaler,
    )

    assert fused["perturbations"] == ["A", "B"]
    assert fused["predictions"].shape == (2, n_genes)
    assert fused["variance_predictions"].shape == (2, n_genes)
    np.testing.assert_array_equal(
        fused["n_modalities_used"], np.asarray([2, 2], dtype=np.int64)
    )

    # Check that weights are correctly applied
    assert fused["coverage"]["A"]["weights"]["m1"] == pytest.approx(0.7, rel=1e-5)
    assert fused["coverage"]["A"]["weights"]["m2"] == pytest.approx(0.3, rel=1e-5)


def test_fuse_stacking_split_handles_missing_modalities() -> None:
    mod = _load_tabicl_multiview_module()
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    n_pca = 2
    n_genes = 4

    gene_pca = PCA(n_components=n_pca)
    gene_scaler = StandardScaler()
    np.random.seed(42)
    dummy_genes = np.random.randn(10, n_genes).astype(np.float32)
    scaled = gene_scaler.fit_transform(dummy_genes)
    gene_pca.fit(scaled)

    gene_index = {"A": 0, "B": 1, "C": 2}
    gene_matrix = np.random.randn(3, n_genes).astype(np.float32)

    # m1 has A, B; m2 has B, C
    per_modality = {
        "m1": {
            "val": {
                "perturbations": ["A", "B"],
                "mean_pca": np.asarray([[1.0, 0.0], [0.5, 0.5]], dtype=np.float32),
                "variance_pca": np.ones((2, n_pca), dtype=np.float32) * 0.1,
            }
        },
        "m2": {
            "val": {
                "perturbations": ["B", "C"],
                "mean_pca": np.asarray([[0.5, 0.5], [0.0, 1.0]], dtype=np.float32),
                "variance_pca": np.ones((2, n_pca), dtype=np.float32) * 0.2,
            }
        },
    }

    weights = np.asarray([0.6, 0.4], dtype=np.float32)
    modality_order = ["m1", "m2"]

    fused = mod._fuse_stacking_split(
        per_modality=per_modality,
        split_name="val",
        gene_index=gene_index,
        gene_matrix=gene_matrix,
        weights=weights,
        modality_order=modality_order,
        reference_gene_pca=gene_pca,
        reference_gene_scaler=gene_scaler,
    )

    assert fused["perturbations"] == ["A", "B", "C"]
    # A: only m1, weights renormalized to [1.0]
    assert fused["coverage"]["A"]["n_available"] == 1
    assert fused["coverage"]["A"]["weights"]["m1"] == pytest.approx(1.0, rel=1e-5)
    # B: both, weights [0.6, 0.4]
    assert fused["coverage"]["B"]["n_available"] == 2
    # C: only m2, weights renormalized to [1.0]
    assert fused["coverage"]["C"]["n_available"] == 1
    assert fused["coverage"]["C"]["weights"]["m2"] == pytest.approx(1.0, rel=1e-5)


def test_fit_single_modality_returns_pca_space_predictions() -> None:
    mod = _load_tabicl_multiview_module()

    class _FakeRegressor:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def fit(self, x: np.ndarray, y: np.ndarray, kv_cache: bool = False) -> None:
            del x, kv_cache
            self._bias = float(np.mean(y))

        def predict(self, x: np.ndarray, output_type: str = "mean") -> np.ndarray:
            if isinstance(output_type, list):
                return {key: self.predict(x, output_type=key) for key in output_type}
            n = x.shape[0]
            if output_type == "mean":
                return np.full((n,), self._bias, dtype=np.float32)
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

    # Check PCA-space predictions are returned
    assert "mean_pca" in out["split_tables"]["val"]
    assert "variance_pca" in out["split_tables"]["val"]
    assert "true_pca" in out["split_tables"]["val"]
    assert out["split_tables"]["val"]["mean_pca"].shape == (1, 2)
    assert out["split_tables"]["val"]["variance_pca"].shape == (1, 2)
    assert out["split_tables"]["val"]["true_pca"].shape == (1, 2)

    # Check transformers are returned
    assert "gene_pca" in out
    assert "gene_scaler" in out
    assert out["gene_pca"] is not None
