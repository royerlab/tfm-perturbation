import importlib.util
from pathlib import Path

import numpy as np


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


def test_mean_over_quantiles_returns_point_prediction() -> None:
    mod = _load_tabicl_multiview_module()
    quantiles = np.asarray(
        [
            [[1.0, 3.0], [3.0, 5.0], [5.0, 7.0]],
            [[2.0, 4.0], [4.0, 6.0], [6.0, 8.0]],
        ],
        dtype=np.float32,
    )
    points = mod._mean_over_quantiles(quantiles)
    np.testing.assert_allclose(points, np.asarray([[3.0, 5.0], [4.0, 6.0]], dtype=np.float32))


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


def test_fuse_uniform_split_handles_missing_modalities() -> None:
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
                "predictions": np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                "quantiles": np.asarray(
                    [
                        [[0.0, 1.0], [1.0, 2.0]],
                        [[2.0, 3.0], [3.0, 4.0]],
                    ],
                    dtype=np.float32,
                ),
            }
        },
        "m2": {
            "val": {
                "perturbations": ["B", "C"],
                "predictions": np.asarray([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32),
                "quantiles": np.asarray(
                    [
                        [[4.0, 5.0], [5.0, 6.0]],
                        [[6.0, 7.0], [7.0, 8.0]],
                    ],
                    dtype=np.float32,
                ),
            }
        },
    }

    fused = mod._fuse_uniform_split(
        per_modality=per_modality,
        split_name="val",
        gene_index=gene_index,
        gene_matrix=gene_matrix,
    )
    assert fused["perturbations"] == ["A", "B", "C"]
    np.testing.assert_allclose(
        fused["predictions"],
        np.asarray(
            [
                [1.0, 2.0],    # A only from m1
                [4.0, 5.0],    # B mean(m1,m2)
                [7.0, 8.0],    # C only from m2
            ],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(fused["n_modalities_used"], np.asarray([1, 2, 1], dtype=np.int64))
