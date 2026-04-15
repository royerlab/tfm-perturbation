"""Create 5-fold cross-validation splits for zscape Prophet training.

Folds hold out perturbations at the gene level. Related perturbations
(gene families, mut variants) are kept in the same fold. Controls are
always in the training set.

Each row in the data is a unique (cell_type x perturbation x timepoint)
observation (embryo replicates already averaged in process_zscape.py).

Output:
    /hpc/projects/icd.fast.ops/multpert/zscape/cv_splits/
        fold_{0..4}_train.csv
        fold_{0..4}_val.csv
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path("/hpc/projects/icd.fast.ops/multpert/zscape")

# Perturbation families kept together, balanced by number of
# (perturbation x timepoint) conditions.
FOLDS = {
    0: [  # 16 conditions
        "tbx16",
        "tbx16-mut",
        "tbx16-msgn1",
        "tbx16-tbx16l",
        "foxi1",
        "wnt3a-wnt8",
    ],
    1: [  # 14 conditions
        "mafba",
        "mafba-mut",
        "cdx4",
        "cdx4-cdx1a",
        "phox2a",
    ],
    2: [  # 15 conditions
        "noto",
        "noto-mut",
        "hgfa",
        "hgfa-mut",
        "smo",
        "tbxta",
    ],
    3: [  # 15 conditions
        "met",
        "met-mut",
        "egr2b",
        "epha4a",
        "tbx1",
        "zc4h2",
    ],
    4: [  # 21 conditions
        "tfap2a",
        "tfap2a-foxd3",
        "foxd3",
        "hand2",
        "hoxb1a",
    ],
}


def main():
    df = pd.read_csv(DATA_DIR / "prophet_train_df.csv")

    # Controls (iv1 == "negative_gene") always in train
    ctrl_mask = df["iv1"] == "negative_gene"
    ctrl_df = df[ctrl_mask]
    pert_df = df[~ctrl_mask]

    # Verify all perturbations are assigned to a fold
    all_assigned = {p for perts in FOLDS.values() for p in perts}
    all_perts = set(pert_df["iv1"].unique())
    missing = all_perts - all_assigned
    extra = all_assigned - all_perts
    if missing:
        print(f"WARNING: perturbations not assigned to any fold: {missing}")
    if extra:
        print(f"WARNING: fold assignments not in data: {extra}")

    splits_dir = DATA_DIR / "cv_splits"
    splits_dir.mkdir(exist_ok=True)

    print(
        f"{'Fold':<6} {'Train rows':>12} {'Train conds':>13} "
        f"{'Val rows':>10} {'Val conds':>11} {'Val perts':>11}"
    )
    print("-" * 70)

    for fold_id, held_out in FOLDS.items():
        val_mask = pert_df["iv1"].isin(held_out)
        val_df = pert_df[val_mask]
        train_pert = pert_df[~val_mask]
        train_df = pd.concat([ctrl_df, train_pert], ignore_index=True)

        train_df.to_csv(splits_dir / f"fold_{fold_id}_train.csv", index=False)
        val_df.to_csv(splits_dir / f"fold_{fold_id}_val.csv", index=False)

        n_train_cond = train_df.groupby(["iv1", "phenotype"]).ngroups
        n_val_cond = val_df.groupby(["iv1", "phenotype"]).ngroups
        n_val_perts = val_df["iv1"].nunique()
        print(
            f"{fold_id:<6} {len(train_df):>12,} {n_train_cond:>13} "
            f"{len(val_df):>10,} {n_val_cond:>11} "
            f"{n_val_perts:>11}  {held_out}"
        )

    print(f"\nSaved to {splits_dir}/")


if __name__ == "__main__":
    main()
