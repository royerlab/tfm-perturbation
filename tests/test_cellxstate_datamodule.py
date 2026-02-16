import warnings
import json

import anndata as ad  # type: ignore[import-untyped]
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import scipy.sparse as sp  # type: ignore[import-untyped]
import torch

from ops_multi_modal.datamodules.cellxstate import (  # type: ignore[import-untyped]
    CellxstateLightningDataModule,
)


def _make_rna_adata() -> ad.AnnData:
    x = sp.csr_matrix(
        np.array(
            [
                [1, 0, 2, 3],  # A
                [2, 1, 0, 4],  # A
                [5, 1, 1, 0],  # A
                [3, 2, 0, 1],  # A
                [1, 1, 2, 1],  # B
                [2, 2, 0, 2],  # B
                [3, 0, 1, 3],  # B
                [4, 1, 1, 1],  # B
                [0, 2, 2, 0],  # C
                [1, 3, 1, 1],  # C
                [2, 1, 3, 0],  # C
                [1, 0, 1, 2],  # C
            ],
            dtype=np.float32,
        )
    )
    obs = pd.DataFrame(
        {
            "Batch": ["b1"] * 6 + ["b2"] * 6,
            "perturbation": ["A"] * 4 + ["B"] * 4 + ["C"] * 4,
        },
        index=[f"rna_cell_{i}" for i in range(12)],
    )
    return ad.AnnData(X=x, obs=obs)


def _make_imaging_adata() -> ad.AnnData:
    x = np.array(
        [
            [10.0, 10.5, 11.0],  # A
            [20.0, 20.5, 21.0],  # A
            [30.0, 30.5, 31.0],  # B
            [40.0, 40.5, 41.0],  # C
            [50.0, 50.5, 51.0],  # C
        ],
        dtype=np.float32,
    )
    obs = pd.DataFrame(
        {"perturbation": ["A", "A", "B", "C", "C"]},
        index=[f"img_cell_{i}" for i in range(5)],
    )
    return ad.AnnData(X=x, obs=obs)


def _write_zarr_pair(tmp_path):
    rna_path = tmp_path / "rna.zarr"
    imaging_path = tmp_path / "imaging.zarr"
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                "Writing zarr v2 data will no longer be the default "
                "in the next minor release.*"
            ),
            category=UserWarning,
        )
        _make_rna_adata().write_zarr(rna_path)
        _make_imaging_adata().write_zarr(imaging_path)
    return str(rna_path), str(imaging_path)


def _write_split_dir(tmp_path, split_id=0, train=None, val=None, test=None):
    split_dir = tmp_path / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_path = split_dir / f"seed_{split_id}.json"
    payload = {
        "train": ["A"] if train is None else train,
        "val": ["B"] if val is None else val,
        "test": ["C"] if test is None else test,
    }
    split_path.write_text(json.dumps(payload), encoding="utf-8")
    return str(split_dir), split_id


def test_batch_dictionary_shapes_and_keys(tmp_path):
    rna_path, imaging_path = _write_zarr_pair(tmp_path)
    split_dir, split_id = _write_split_dir(tmp_path)
    dm = CellxstateLightningDataModule(
        rna_zarr_path=rna_path,
        imaging_zarr_path=imaging_path,
        n_images=3,
        batch_size=2,
        split_dir=split_dir,
        split_id=split_id,
        seed=123,
    )
    dm.setup()
    batch = next(iter(dm.train_dataloader()))

    assert {
        "counts",
        "genes",
        "library_size",
        "batch",
        "perturbation",
        "perturbation_label",
        "imaging",
    }.issubset(set(batch.keys()))
    assert batch["counts"].ndim == 2
    assert batch["genes"].ndim == 2
    assert batch["library_size"].shape == (2, 1)
    assert batch["batch"].ndim == 1
    assert isinstance(batch["perturbation"], list)
    assert len(batch["perturbation"]) == 2
    assert batch["imaging"].shape == (2, 3, 3)
    assert batch["counts"].dtype == torch.float32
    assert batch["genes"].dtype == torch.long
    assert batch["library_size"].dtype == torch.float32
    assert batch["batch"].dtype == torch.long
    assert batch["imaging"].dtype == torch.float32
    assert batch["perturbation_label"].dtype == torch.long


def test_perturbation_conditioned_imaging_sampling(tmp_path):
    rna_path, imaging_path = _write_zarr_pair(tmp_path)
    split_dir, split_id = _write_split_dir(tmp_path)
    dm = CellxstateLightningDataModule(
        rna_zarr_path=rna_path,
        imaging_zarr_path=imaging_path,
        n_images=3,
        batch_size=1,
        split_dir=split_dir,
        split_id=split_id,
        seed=7,
    )
    dm.setup()

    assert dm.train_dataset is not None
    dataset = dm.train_dataset
    for i in range(len(dataset)):
        item = dataset[i]
        perturbation = item["perturbation"]
        imaging_values = item["imaging"].numpy()

        if perturbation == "A":
            allowed = {
                tuple(np.array([10.0, 10.5, 11.0], dtype=np.float32)),
                tuple(np.array([20.0, 20.5, 21.0], dtype=np.float32)),
            }
        elif perturbation == "B":
            allowed = {tuple(np.array([30.0, 30.5, 31.0], dtype=np.float32))}
        elif perturbation == "C":
            allowed = {
                tuple(np.array([40.0, 40.5, 41.0], dtype=np.float32)),
                tuple(np.array([50.0, 50.5, 51.0], dtype=np.float32)),
            }
        else:
            pytest.fail("Unexpected perturbation in dataset.")

        for row in imaging_values:
            assert tuple(row) in allowed


def test_padding_for_low_image_perturbations(tmp_path):
    rna_path, imaging_path = _write_zarr_pair(tmp_path)
    split_dir, split_id = _write_split_dir(
        tmp_path, train=["B"], val=["A"], test=["C"]
    )
    dm = CellxstateLightningDataModule(
        rna_zarr_path=rna_path,
        imaging_zarr_path=imaging_path,
        n_images=4,
        batch_size=1,
        split_dir=split_dir,
        split_id=split_id,
        seed=11,
    )
    dm.setup()

    assert dm.train_dataset is not None
    dataset = dm.train_dataset
    b_rows = [
        dataset[i]["imaging"].numpy()
        for i in range(len(dataset))
        if dataset[i]["perturbation"] == "B"
    ]
    assert b_rows, "Expected at least one B sample after shared perturbation filtering."
    assert b_rows[0].shape == (4, 3)
    unique_rows = np.unique(b_rows[0], axis=0)
    assert unique_rows.shape[0] == 1


def test_json_defined_perturbation_split(tmp_path):
    rna_path, imaging_path = _write_zarr_pair(tmp_path)
    split_dir, split_id = _write_split_dir(tmp_path)
    dm = CellxstateLightningDataModule(
        rna_zarr_path=rna_path,
        imaging_zarr_path=imaging_path,
        n_images=2,
        batch_size=2,
        split_dir=split_dir,
        split_id=split_id,
        seed=3,
    )
    dm.setup()

    assert dm.train_dataset is not None
    assert dm.val_dataset is not None
    assert dm.test_dataset is not None

    train_perts = set(dm.train_dataset.perturbations.tolist())
    val_perts = set(dm.val_dataset.perturbations.tolist())
    test_perts = set(dm.test_dataset.perturbations.tolist())

    assert train_perts == {"A"}
    assert val_perts == {"B"}
    assert test_perts == {"C"}


def test_raises_on_mismatched_perturbation_sets(tmp_path):
    rna_path = tmp_path / "rna.zarr"
    imaging_path = tmp_path / "imaging.zarr"
    rna = _make_rna_adata()
    imaging = _make_imaging_adata()
    imaging = imaging[imaging.obs["perturbation"] != "C"].copy()

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                "Writing zarr v2 data will no longer be the default "
                "in the next minor release.*"
            ),
            category=UserWarning,
        )
        rna.write_zarr(rna_path)
        imaging.write_zarr(imaging_path)

    dm = CellxstateLightningDataModule(
        rna_zarr_path=str(rna_path),
        imaging_zarr_path=str(imaging_path),
        n_images=2,
        batch_size=2,
        split_dir=_write_split_dir(tmp_path)[0],
        split_id=0,
    )
    with pytest.raises(ValueError, match="must match exactly"):
        dm.setup()


def test_reproducible_sampling_given_seed(tmp_path):
    rna_path, imaging_path = _write_zarr_pair(tmp_path)
    split_dir, split_id = _write_split_dir(tmp_path)
    dm1 = CellxstateLightningDataModule(
        rna_zarr_path=rna_path,
        imaging_zarr_path=imaging_path,
        n_images=3,
        batch_size=2,
        split_dir=split_dir,
        split_id=split_id,
        seed=99,
    )
    dm2 = CellxstateLightningDataModule(
        rna_zarr_path=rna_path,
        imaging_zarr_path=imaging_path,
        n_images=3,
        batch_size=2,
        split_dir=split_dir,
        split_id=split_id,
        seed=99,
    )
    dm1.setup()
    dm2.setup()

    assert dm1.train_dataset is not None
    assert dm2.train_dataset is not None
    for idx in range(min(3, len(dm1.train_dataset))):
        a = dm1.train_dataset[idx]
        b = dm2.train_dataset[idx]
        assert a["perturbation"] == b["perturbation"]
        assert torch.equal(a["counts"], b["counts"])
        assert torch.equal(a["genes"], b["genes"])
        assert torch.equal(a["library_size"], b["library_size"])
        assert torch.equal(a["batch"], b["batch"])
        assert torch.equal(a["imaging"], b["imaging"])


def test_expressed_sampling_adds_subset_keys(tmp_path):
    rna_path, imaging_path = _write_zarr_pair(tmp_path)
    dm = CellxstateLightningDataModule(
        rna_zarr_path=rna_path,
        imaging_zarr_path=imaging_path,
        n_images=2,
        batch_size=2,
        split_dir=_write_split_dir(tmp_path)[0],
        split_id=0,
        sample_genes="expressed",
        genes_seq_len=8,
    )
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert "genes_subset" in batch
    assert "counts_subset" in batch
    assert batch["genes_subset"].shape[1] == 8
    assert batch["counts_subset"].shape[1] == 8


def test_split_id_selects_expected_file(tmp_path):
    rna_path, imaging_path = _write_zarr_pair(tmp_path)
    split_dir, _ = _write_split_dir(tmp_path, split_id=0, train=["A"], val=["B"], test=["C"])
    _write_split_dir(tmp_path, split_id=1, train=["B"], val=["A"], test=["C"])

    dm = CellxstateLightningDataModule(
        rna_zarr_path=rna_path,
        imaging_zarr_path=imaging_path,
        n_images=2,
        batch_size=2,
        split_dir=split_dir,
        split_id=1,
    )
    dm.setup()
    assert dm.train_dataset is not None
    assert set(dm.train_dataset.perturbations.tolist()) == {"B"}
