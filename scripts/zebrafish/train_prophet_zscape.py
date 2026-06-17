"""Train Prophet on zscape zebrafish data with 5-fold CV.

Usage:
    python scripts/zebrafish/train_prophet_zscape.py --fold 0
    python scripts/zebrafish/train_prophet_zscape.py --fold 0 --config scripts/zebrafish/prophet_config.yaml
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

DATA_DIR = Path("/hpc/projects/icd.fast.ops/multpert/zscape")
DEFAULT_CONFIG = Path(__file__).parent / "prophet_config.yaml"
DEFAULT_OUTPUT = DATA_DIR / "results" / "prophet"


def compute_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-condition and summary metrics.

    Groups by (iv1, phenotype) — each group has 99 cell type proportions.
    Returns per-condition metrics and aggregated summary.
    """
    records = []
    for (iv1, phenotype), grp in df.groupby(["iv1", "phenotype"]):
        true = grp["value"].values
        pred = grp["pred"].values
        sp_corr, sp_pval = spearmanr(true, pred)
        r2 = r2_score(true, pred) if np.var(true) > 0 else np.nan
        records.append(
            {
                "iv1": iv1,
                "phenotype": phenotype,
                "spearman": sp_corr,
                "spearman_pval": sp_pval,
                "r2": r2,
                "n_cell_types": len(grp),
            }
        )

    per_cond = pd.DataFrame(records)

    # Summary: mean ± std across conditions
    summary_rows = []
    for metric in ["spearman", "r2"]:
        vals = per_cond[metric].dropna()
        summary_rows.append(
            {
                "metric": metric,
                "mean": vals.mean(),
                "std": vals.std(),
                "median": vals.median(),
                "n_conditions": len(vals),
            }
        )

    # Per-perturbation aggregates (across timepoints)
    for iv1, grp in per_cond.groupby("iv1"):
        for metric in ["spearman", "r2"]:
            vals = grp[metric].dropna()
            summary_rows.append(
                {
                    "metric": f"{metric}__{iv1}",
                    "mean": vals.mean(),
                    "std": vals.std(),
                    "median": vals.median(),
                    "n_conditions": len(vals),
                }
            )

    summary = pd.DataFrame(summary_rows)
    return per_cond, summary


def main():
    parser = argparse.ArgumentParser(
        description="Train Prophet on zscape zebrafish data"
    )
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--splits-dir",
        type=str,
        default=str(DATA_DIR / "cv_splits"),
        help="Directory containing fold_{N}_train.csv / fold_{N}_val.csv",
    )
    args = parser.parse_args()

    fold = args.fold
    output_dir = Path(args.output_dir) / f"fold_{fold}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load config as namespace (Prophet needs attribute access)
    with open(args.config) as f:
        config_dict = yaml.safe_load(f)

    def _dict_to_ns(d):
        for k, v in d.items():
            if isinstance(v, dict):
                d[k] = _dict_to_ns(v)
        return SimpleNamespace(**d)

    config = _dict_to_ns(config_dict)
    print(f"Config: {args.config}")
    print(f"Fold: {fold}, Output: {output_dir}")

    # Load data
    splits_dir = Path(args.splits_dir)
    train_df = pd.read_csv(splits_dir / f"fold_{fold}_train.csv")
    val_df = pd.read_csv(splits_dir / f"fold_{fold}_val.csv")
    print(f"Train: {len(train_df)} rows, Val: {len(val_df)} rows")

    # PyTorch 2.6+ defaults weights_only=True for torch.load, but Prophet
    # checkpoints contain numpy types. Monkey-patch to allow loading.
    import torch

    _orig_torch_load = torch.load
    torch.load = lambda *a, **kw: _orig_torch_load(*a, **{**kw, "weights_only": False})

    # Init Prophet with config (needed to build model from scratch)
    from prophet import Prophet

    model = Prophet(
        iv_emb_path=str(DATA_DIR / "prophet_iv_embedding.csv"),
        cl_emb_path=str(DATA_DIR / "prophet_cl_embedding.csv"),
        ph_emb_path=str(DATA_DIR / "prophet_ph_embedding.csv"),
        config=config,
    )

    # Train
    print("Training...")
    model.train(
        df=train_df,
        val_df=val_df,
        test_df=val_df,  # workaround: Prophet crashes if test_df is None
        iv_col=["iv1", "iv2"],
        cl_col="cell_line",
        ph_col="phenotype",
        readout_col="value",
        model_config=config,
        checkpoint_dirpath=str(output_dir),
    )

    # Predict
    print("Predicting...")
    preds = model.predict(val_df)
    preds.to_csv(output_dir / "predictions.csv", index=False)
    print(f"Saved predictions: {len(preds)} rows")

    # Metrics
    print("Computing metrics...")
    per_cond, summary = compute_metrics(preds)
    per_cond.to_csv(output_dir / "metrics_per_condition.csv", index=False)
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)

    # Print summary
    print("\n=== Results ===")
    for _, row in summary[summary["metric"].isin(["spearman", "r2"])].iterrows():
        print(
            f"  {row['metric']}: {row['mean']:.4f} ± {row['std']:.4f} (n={int(row['n_conditions'])})"
        )

    print(f"\nAll outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
