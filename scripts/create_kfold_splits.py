"""Create 5-fold CV splits for CD4 GW datasets.

Generates proper KFold splits where:
- Non-control perturbations are divided into 5 disjoint folds
- For fold i: test=fold_i, val=fold_(i+1)%5, train=remaining 3 folds + control
- Control is always in train
- Output format: {"train": [...], "val": [...], "test": [...]}

Usage:
    python scripts/create_kfold_splits.py --dataset cd4_gw_d1
    python scripts/create_kfold_splits.py --dataset cd4_gw_d2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
from sklearn.model_selection import KFold

DATA_ROOT = Path("/hpc/projects/icd.fast.ops/multpert/presage/data")
SPLITS_ROOT = Path("/hpc/projects/icd.fast.ops/multpert/presage/splits")
CONTROL_LABEL = "control"
# Perturbation labels that normalize_perturbation_label() maps to "control"
# (gene CTRL exists in genome-wide screens but collides with control alias)
CONTROL_ALIASES = {"control", "CTRL"}
N_FOLDS = 5
SEED = 42


def main(dataset: str) -> None:
    h5ad_path = DATA_ROOT / dataset / "perturb_processed.h5ad"
    adata = ad.read_h5ad(h5ad_path, backed="r")
    all_perts = adata.obs["perturbation"].unique().tolist()

    # Separate control/aliases from perturbations to split
    always_train = sorted([p for p in all_perts if p in CONTROL_ALIASES])
    non_control = sorted([p for p in all_perts if p not in CONTROL_ALIASES])
    assert CONTROL_LABEL in all_perts, f"'{CONTROL_LABEL}' not found in {dataset}"
    print(
        f"{dataset}: {len(all_perts)} total, {len(non_control)} non-control, always_train={always_train}"
    )

    # KFold on non-control perturbations
    non_control_arr = np.array(non_control)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_indices = [test_idx for _, test_idx in kf.split(non_control_arr)]

    # Write splits: fold i = test, fold (i+1)%5 = val, rest = train
    out_dir = SPLITS_ROOT / f"{dataset}_random_splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(N_FOLDS):
        test_idx = fold_indices[i]
        val_idx = fold_indices[(i + 1) % N_FOLDS]
        train_idx = np.concatenate(
            [fold_indices[(i + j) % N_FOLDS] for j in range(2, N_FOLDS)]
        )

        test_perts = non_control_arr[test_idx].tolist()
        val_perts = non_control_arr[val_idx].tolist()
        train_perts = always_train + non_control_arr[train_idx].tolist()

        split = {"train": train_perts, "val": val_perts, "test": test_perts}
        out_path = out_dir / f"seed_{i}.json"
        out_path.write_text(json.dumps(split, indent=2), encoding="utf-8")

        print(
            f"  Fold {i}: train={len(train_perts)} val={len(val_perts)} "
            f"test={len(test_perts)}"
        )

    # Verify: test sets are disjoint and cover all non-control perturbations
    all_test = set()
    for i in range(N_FOLDS):
        with open(out_dir / f"seed_{i}.json") as f:
            s = json.load(f)
        test_set = set(s["test"])
        assert not (all_test & test_set), f"Fold {i} test overlaps with previous folds"
        all_test |= test_set
    assert all_test == set(non_control), (
        "Test sets don't cover all non-control perturbations"
    )
    print(
        f"  Verified: {N_FOLDS} disjoint test folds covering all {len(non_control)} perturbations"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", required=True, help="Dataset name (e.g. cd4_gw_d1)"
    )
    args = parser.parse_args()
    main(args.dataset)
