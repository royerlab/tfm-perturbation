"""Tests for the tfm-cellmatch CLI argument handling (pure, no ML deps)."""

import pytest

from tfm_perturbation import cli


def _parse(args):
    return cli._build_parser().parse_args(args)


def test_defaults_are_tabicl_and_ot():
    args = _parse(
        [
            "--data",
            "d.h5ad",
            "--source-cell-type",
            "T cells",
            "--target-cell-types",
            "NK cells",
        ]
    )
    ov = cli._build_overrides(args)
    assert "model=transcriptomics/tabicl_cellmatch_base" in ov
    assert "model.matching_method=ot" in ov
    assert "model.data_file_path=d.h5ad" in ov
    # values with spaces are kept as a single override token
    assert "model.source_cell_type=T cells" in ov
    assert "model.target_cell_types=[NK cells]" in ov
    # optional flags are omitted when not provided
    assert not any(o.startswith("model.n_pca=") for o in ov)
    assert not any(o.startswith("output_dir=") for o in ov)


def test_every_model_maps_to_its_config_group():
    for name, cfg in cli.MODEL_CONFIGS.items():
        args = _parse(
            [
                "--model",
                name,
                "--data",
                "d.h5ad",
                "--source-cell-type",
                "T",
                "--target-cell-types",
                "NK",
            ]
        )
        assert f"model={cfg}" in cli._build_overrides(args)


def test_nn_matching_target_list_and_optional_overrides():
    args = _parse(
        [
            "--model",
            "tabpfn",
            "--matching",
            "nn",
            "--data",
            "d.h5ad",
            "--source-cell-type",
            "T cells",
            "--target-cell-types",
            "NK cells",
            "B cells",
            "Myeloid cells",
            "--n-pca",
            "100",
            "--output-dir",
            "runs/x",
            "model.tabicl_regressor.n_estimators=16",
        ]
    )
    ov = cli._build_overrides(args)
    assert "model=transcriptomics/tabpfn_cellmatch_base" in ov
    assert "model.matching_method=nn" in ov
    assert "model.target_cell_types=[NK cells,B cells,Myeloid cells]" in ov
    assert "model.n_pca=100" in ov
    assert "output_dir=runs/x" in ov
    # trailing positional args are passed through verbatim, in order, last
    assert ov[-1] == "model.tabicl_regressor.n_estimators=16"


def test_invalid_model_is_rejected():
    with pytest.raises(SystemExit):
        _parse(
            [
                "--model",
                "bogus",
                "--data",
                "d.h5ad",
                "--source-cell-type",
                "T",
                "--target-cell-types",
                "NK",
            ]
        )
