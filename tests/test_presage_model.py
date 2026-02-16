import importlib.util
import json
from pathlib import Path

import pytest


def _load_presage_model_cls():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "ops_multi_modal"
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
