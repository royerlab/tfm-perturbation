import importlib.util
from pathlib import Path

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import pytest
from omegaconf import OmegaConf


def _load_tabicl_module():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "scripts"
        / "tabicl_infer.py"
    )
    spec = importlib.util.spec_from_file_location(
        "opsmm_tabicl_infer_script", str(module_path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load tabicl_infer.py module for tests.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolve_target_component_indices_respects_max_components():
    mod = _load_tabicl_module()
    cfg = OmegaConf.create({"execution": {"max_components": 3}})
    indices = mod._resolve_target_component_indices(cfg, n_components=8)
    np.testing.assert_array_equal(indices, np.array([0, 1, 2], dtype=np.int64))


def test_resolve_target_component_indices_raises_on_invalid_max():
    mod = _load_tabicl_module()
    cfg = OmegaConf.create({"execution": {"max_components": 9}})
    with pytest.raises(ValueError):
        mod._resolve_target_component_indices(cfg, n_components=8)


def test_align_modalities_by_perturbation_aligns_order():
    mod = _load_tabicl_module()
    gene_adata = ad.AnnData(
        X=np.zeros((2, 3), dtype=np.float32),
        obs={"perturbation": ["B", "A"]},
    )
    gene_adata.layers["mean"] = np.asarray(
        [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]], dtype=np.float32
    )

    rep_adata = ad.AnnData(
        X=np.zeros((2, 2), dtype=np.float32),
        obs={"perturbation": ["A", "B"]},
    )
    rep_adata.layers["mean"] = np.asarray(
        [[1.0, 2.0], [3.0, 4.0]], dtype=np.float32
    )

    rep_mat, gene_mat, labels = mod._align_modalities_by_perturbation(
        gene_adata=gene_adata,
        representation_adata=rep_adata,
        perturbation_key="perturbation",
    )

    np.testing.assert_array_equal(labels, np.array(["A", "B"], dtype=str))
    np.testing.assert_array_equal(rep_mat, np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(
        gene_mat, np.array([[20.0, 21.0, 22.0], [10.0, 11.0, 12.0]])
    )


def test_save_outputs_npz_contains_full_and_pca_arrays(tmp_path):
    mod = _load_tabicl_module()
    cfg = OmegaConf.create(
        {
            "output": {
                "output_path": str(tmp_path / "tabicl_predictions.npz"),
                "save_format": "npz",
                "overwrite": True,
            }
        }
    )
    results = {
        "0": {
            "target_component_indices": np.array([0, 1], dtype=np.int64),
            "val": {
                "perturbations": ["P1", "P2"],
                "predictions": np.ones((2, 4), dtype=np.float32),
                "true_values": np.ones((2, 4), dtype=np.float32),
                "predictions_pca": np.ones((2, 2), dtype=np.float32),
                "true_values_pca": np.ones((2, 2), dtype=np.float32),
            },
            "test": {
                "perturbations": ["P3"],
                "predictions": np.ones((1, 4), dtype=np.float32),
                "true_values": np.ones((1, 4), dtype=np.float32),
                "predictions_pca": np.ones((1, 2), dtype=np.float32),
                "true_values_pca": np.ones((1, 2), dtype=np.float32),
            },
        }
    }
    metadata = {"ok": True}

    out_path, metadata_path = mod._save_outputs(cfg=cfg, results=results, metadata=metadata)
    assert out_path.exists()
    assert metadata_path.exists()
    npz = np.load(out_path)
    assert "0_val_predictions" in npz
    assert "0_val_predictions_pca" in npz
    assert "0_test_predictions" in npz
    assert "0_test_predictions_pca" in npz
    assert tuple(npz["0_val_predictions"].shape) == (2, 4)
    assert tuple(npz["0_val_predictions_pca"].shape) == (2, 2)
