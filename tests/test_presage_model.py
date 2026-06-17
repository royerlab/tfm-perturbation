import importlib.util
import json
from pathlib import Path

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import pytest


def _load_presage_model_cls():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "pfn_perturbation"
        / "models"
        / "transcriptomics"
        / "presage.py"
    )
    spec = importlib.util.spec_from_file_location("opsmm_presage", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load PRESAGE model module for tests.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PRESAGEModel


def test_load_fold_splits_with_nested_folds(tmp_path):
    presage_model_cls = _load_presage_model_cls()
    payload = {
        "0": {"train": ["A"], "val": ["B"], "test": ["C"]},
        "1": {"train": ["D"], "val": ["E"], "test": ["F"]},
    }
    split_path = tmp_path / "fold_splits.json"
    split_path.write_text(json.dumps(payload), encoding="utf-8")

    model = presage_model_cls(
        presage_repo_path="/hpc/mydata/giovanni.palla/repos/PRESAGE",
        split_json_path=str(split_path),
        split_id=1,
    )
    splits = model._load_fold_splits(1)
    assert splits["train"] == ["D"]
    assert splits["val"] == ["E"]
    assert splits["test"] == ["F"]


def test_load_fold_splits_direct_schema(tmp_path):
    presage_model_cls = _load_presage_model_cls()
    payload = {"train": ["A"], "val": ["B"], "test": ["C"]}
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps(payload), encoding="utf-8")

    model = presage_model_cls(
        presage_repo_path="/hpc/mydata/giovanni.palla/repos/PRESAGE",
        split_json_path=str(split_path),
    )
    splits = model._load_fold_splits(0)
    assert splits == payload


def test_load_fold_splits_missing_fold_raises(tmp_path):
    presage_model_cls = _load_presage_model_cls()
    payload = {"0": {"train": ["A"], "val": ["B"], "test": ["C"]}}
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps(payload), encoding="utf-8")

    model = presage_model_cls(
        presage_repo_path="/hpc/mydata/giovanni.palla/repos/PRESAGE",
        split_json_path=str(split_path),
    )
    with pytest.raises(KeyError):
        model._load_fold_splits(2)


def test_local_scperturbdata_pseudobulk_subtracts_ntc_mean():
    presage_model_cls = _load_presage_model_cls()
    dataset_cls = presage_model_cls._build_local_dm.__globals__["_LocalScPerturbData"]

    X = np.array(
        [
            [1.0, 2.0, 3.0],  # NTC
            [3.0, 4.0, 5.0],  # NTC
            [5.0, 7.0, 9.0],  # GENE1
            [7.0, 9.0, 11.0],  # GENE1
            [1.0, 1.0, 1.0],  # GENE2
            [3.0, 1.0, 1.0],  # GENE2
        ],
        dtype=np.float32,
    )
    obs = {"perturbation": ["NTC", "NTC", "GENE1", "GENE1", "GENE2", "GENE2"]}
    adata = ad.AnnData(X=X, obs=obs, var={"gene_name": ["GENE1", "GENE2", "GENE3"]})
    adata.var_names = np.array(["GENE1", "GENE2", "GENE3"], dtype=object)

    dataset = dataset_cls(
        adata=adata,
        perturb_field="perturbation",
        control_key="NTC",
        use_pseudobulk=True,
        z_score=False,
    )
    assert len(dataset) == 2
    by_pert = {
        key: dataset.X[idx] for idx, key in enumerate(dataset.perturb_keys.tolist())
    }
    np.testing.assert_allclose(
        by_pert["GENE1"], np.array([4.0, 5.0, 6.0], dtype=np.float32)
    )
    np.testing.assert_allclose(
        by_pert["GENE2"], np.array([0.0, -2.0, -3.0], dtype=np.float32)
    )


def test_local_scperturbdata_drops_unmeasured_perturbations():
    presage_model_cls = _load_presage_model_cls()
    dataset_cls = presage_model_cls._build_local_dm.__globals__["_LocalScPerturbData"]

    X = np.array(
        [
            [1.0, 1.0],  # NTC
            [1.0, 1.0],  # NTC
            [2.0, 2.0],  # GENE1
            [3.0, 3.0],  # MISSING_GENE
        ],
        dtype=np.float32,
    )
    obs = {"perturbation": ["NTC", "NTC", "GENE1", "MISSING_GENE"]}
    adata = ad.AnnData(X=X, obs=obs, var={"gene_name": ["GENE1", "GENE2"]})
    adata.var_names = np.array(["GENE1", "GENE2"], dtype=object)

    dataset = dataset_cls(
        adata=adata,
        perturb_field="perturbation",
        control_key="NTC",
        use_pseudobulk=True,
        z_score=False,
    )
    assert set(dataset.perturb_keys.tolist()) == {"GENE1"}
