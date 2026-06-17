r"""Command-line entrypoint for the cell-match perturbation pipeline.

This is a thin, opinionated wrapper around the Hydra training script
(``experiments/scripts/train.py``). It exposes a small argument surface for the
core use case of this package: running tabular foundation models (TabICL,
TabPFN) and a classical baseline (CatBoost) on cross-cell-type perturbation
response prediction, with either nearest-neighbour (``nn``) or optimal-transport
(``ot``) cell matching.

After ``pip install -e .`` the entrypoint is available as ``pfn-cellmatch``::

    pfn-cellmatch --model tabicl --matching ot \
        --data data/donor_1_hvg2k.h5ad \
        --source-cell-type "T cells" \
        --target-cell-types "NK cells" "B cells" "Myeloid cells" \
        --n-pca 50 --output-dir runs/tabicl_ot_donor1

Any extra positional arguments are forwarded verbatim as Hydra overrides, e.g.
``model.tabicl_regressor.n_estimators=16``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

#: Friendly model name -> Hydra ``model`` config group.
MODEL_CONFIGS = {
    "tabicl": "transcriptomics/tabicl_cellmatch_base",
    "tabpfn": "transcriptomics/tabpfn_cellmatch_base",
    "catboost": "transcriptomics/catboost_cellmatch_base",
}


def _repo_root() -> Path:
    """Return the repository root (two levels above ``src/pfn_perturbation``)."""
    return Path(__file__).resolve().parents[2]


def _build_overrides(args: argparse.Namespace) -> list[str]:
    """Translate parsed CLI arguments into a Hydra override list."""
    targets = "[" + ",".join(args.target_cell_types) + "]"
    overrides = [
        "--config-name",
        "config",
        f"model={MODEL_CONFIGS[args.model]}",
        f"model.data_file_path={args.data}",
        f"model.source_cell_type={args.source_cell_type}",
        f"model.target_cell_types={targets}",
        f"model.matching_method={args.matching}",
    ]
    if args.n_pca is not None:
        overrides.append(f"model.n_pca={args.n_pca}")
    if args.output_dir is not None:
        overrides.append(f"output_dir={args.output_dir}")
    overrides.extend(args.overrides)
    return overrides


def _build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for ``pfn-cellmatch``."""
    parser = argparse.ArgumentParser(
        prog="pfn-cellmatch",
        description=(
            "Run a tabular foundation model (TabICL/TabPFN) or CatBoost baseline "
            "on cross-cell-type perturbation prediction with NN or OT matching."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Extra positional args are passed through as Hydra overrides, e.g.\n"
            "  pfn-cellmatch --model tabicl --data d.h5ad "
            "--source-cell-type 'T cells' \\\n"
            "    --target-cell-types 'NK cells' -- "
            "model.tabicl_regressor.n_estimators=16"
        ),
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_CONFIGS),
        default="tabicl",
        help="Predictor to use (default: tabicl).",
    )
    parser.add_argument(
        "--matching",
        choices=["nn", "ot"],
        default="ot",
        help="Cell-matching method: nearest-neighbour or optimal transport "
        "(default: ot).",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to the input .h5ad file.",
    )
    parser.add_argument(
        "--source-cell-type",
        required=True,
        help="Source cell type providing the labelled drug responses.",
    )
    parser.add_argument(
        "--target-cell-types",
        required=True,
        nargs="+",
        help="One or more held-out target cell types to predict.",
    )
    parser.add_argument(
        "--n-pca",
        type=int,
        default=None,
        help="Number of PCA components for matching/regression "
        "(default: config value).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for predictions and logs (default: config value).",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Additional raw Hydra overrides (after a `--`).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to the Hydra training script."""
    args = _build_parser().parse_args(argv)
    train_script = _repo_root() / "experiments" / "scripts" / "train.py"
    if not train_script.exists():
        raise SystemExit(
            f"Could not find training script at {train_script}. "
            "Run pfn-cellmatch from a checkout of the repository."
        )
    cmd = [sys.executable, str(train_script), *_build_overrides(args)]
    print("Running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
