"""Create timepoint-holdout CV splits for zscape Prophet training.

A harder companion to `create_cv_splits.py`. Where that script holds out
perturbation families (so every timepoint still appears in train under
other perturbations), this one holds out an entire timepoint.

Two modes:

* default: val = perturbed rows at held-out timepoint; controls
  (`iv1 == "negative_gene"`) stay in train at all timepoints, providing
  a per-timepoint baseline reference. Matches the convention of
  `create_cv_splits.py`. Output: `cv_splits_timepoint/`.
* `--strict`: val = perturbed *and* control rows at held-out timepoint;
  train contains zero rows at the held-out timepoint, so the Mean
  baseline has no `(cell_type, held-out tp)` prior to fall back on.
  Output: `cv_splits_timepoint_strict/`.
"""

import argparse
from pathlib import Path

import pandas as pd

DATA_DIR = Path("/hpc/projects/icd.fast.ops/multpert/zscape")

TIMEPOINTS = ["18hpf", "24hpf", "36hpf", "48hpf", "72hpf"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Also send controls at held-out timepoint to val.",
    )
    args = parser.parse_args()

    df = pd.read_csv(DATA_DIR / "prophet_train_df.csv")

    ctrl_mask = df["iv1"] == "negative_gene"
    ctrl_df = df[ctrl_mask]
    pert_df = df[~ctrl_mask]

    data_tps = set(pert_df["phenotype"].unique())
    missing = set(TIMEPOINTS) - data_tps
    extra = data_tps - set(TIMEPOINTS)
    if missing:
        print(f"WARNING: timepoints not in data: {missing}")
    if extra:
        print(f"WARNING: data timepoints not in fold list: {extra}")

    out_name = "cv_splits_timepoint_strict" if args.strict else "cv_splits_timepoint"
    splits_dir = DATA_DIR / out_name
    splits_dir.mkdir(exist_ok=True)
    print(f"Mode: {'strict' if args.strict else 'controls-in-train'}  →  {splits_dir}")

    print(
        f"{'Fold':<6} {'Held-out tp':<12} {'Train rows':>12} {'Train conds':>13} "
        f"{'Val rows':>10} {'Val conds':>11} {'Val perts':>11}"
    )
    print("-" * 80)

    for fold_id, held_tp in enumerate(TIMEPOINTS):
        if args.strict:
            val_mask = df["phenotype"] == held_tp
            val_df = df[val_mask]
            train_df = df[~val_mask]
        else:
            val_mask = pert_df["phenotype"] == held_tp
            val_df = pert_df[val_mask]
            train_pert = pert_df[~val_mask]
            train_df = pd.concat([ctrl_df, train_pert], ignore_index=True)

        train_df.to_csv(splits_dir / f"fold_{fold_id}_train.csv", index=False)
        val_df.to_csv(splits_dir / f"fold_{fold_id}_val.csv", index=False)

        n_train_cond = train_df.groupby(["iv1", "phenotype"]).ngroups
        n_val_cond = val_df.groupby(["iv1", "phenotype"]).ngroups
        n_val_perts = val_df["iv1"].nunique()
        print(
            f"{fold_id:<6} {held_tp:<12} {len(train_df):>12,} {n_train_cond:>13} "
            f"{len(val_df):>10,} {n_val_cond:>11} {n_val_perts:>11}"
        )

    print(f"\nSaved to {splits_dir}/")


if __name__ == "__main__":
    main()
