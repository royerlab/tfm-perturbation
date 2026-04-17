#!/usr/bin/env python3
"""Generate 3-fold drug train/val/test splits for OTMatch autoresearch."""

import json
from pathlib import Path

import numpy as np
import scanpy as sc

DATA = "/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full/Donor_1_hvg.h5ad"
SEED = 42
N_FOLDS = 3
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.10, 0.20


def main():
    adata = sc.read_h5ad(DATA)
    drugs = sorted(d for d in adata.obs["sm_name"].unique() if d != "Dimethyl Sulfoxide")
    n = len(drugs)
    n_test = round(n * TEST_FRAC)
    n_val = round(n * VAL_FRAC)
    n_train = n - n_test - n_val

    rng = np.random.RandomState(SEED)
    indices = np.arange(n)
    rng.shuffle(indices)

    folds = []
    block = n_test + n_val
    for fold in range(N_FOLDS):
        rolled = np.roll(indices, -fold * block)
        test_idx = sorted(rolled[:n_test])
        val_idx = sorted(rolled[n_test : n_test + n_val])
        train_idx = sorted(rolled[n_test + n_val :])
        folds.append({
            "train": [drugs[i] for i in train_idx],
            "val": [drugs[i] for i in val_idx],
            "test": [drugs[i] for i in test_idx],
        })

    out = {"n_drugs": n, "n_folds": N_FOLDS, "seed": SEED, "folds": folds}
    out_path = Path(__file__).parent / "drug_splits.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path} ({n} drugs, {N_FOLDS} folds: {n_train}/{n_val}/{n_test})")


if __name__ == "__main__":
    main()
