"""Train baseline models on zscape zebrafish data with 5-fold CV.

Supports: mean, bootstrap, catboost, tabicl, tabpfn.

For tabular models (catboost/tabicl/tabpfn): concatenates Prophet embeddings
(iv + cl + ph = 699 features) and fits a regressor on cell type proportions.

Usage:
    python scripts/zebrafish/train_baselines_zscape.py --model mean --fold 0
    python scripts/zebrafish/train_baselines_zscape.py --model catboost --fold 0
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

# TabPFN needs this before any scipy/sklearn import
os.environ.setdefault("SCIPY_ARRAY_API", "1")

DATA_DIR = Path("/hpc/projects/icd.fast.ops/multpert/zscape")
DEFAULT_OUTPUT = DATA_DIR / "results"

MODELS = ["mean", "bootstrap", "catboost", "tabicl", "tabpfn"]


def compute_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-condition and summary metrics."""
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


def load_embeddings() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Prophet embedding CSVs, indexed by name."""
    iv_emb = pd.read_csv(DATA_DIR / "prophet_iv_embedding.csv", index_col=0)
    # iv_emb has a 'type' column before the numeric cols
    if "type" in iv_emb.columns:
        iv_emb = iv_emb.drop(columns=["type"])
    cl_emb = pd.read_csv(DATA_DIR / "prophet_cl_embedding.csv", index_col=0)
    ph_emb = pd.read_csv(DATA_DIR / "prophet_ph_embedding.csv", index_col=0)
    return iv_emb, cl_emb, ph_emb


def build_features(df: pd.DataFrame, iv_emb, cl_emb, ph_emb) -> np.ndarray:
    """Build feature matrix by concatenating embeddings for each row."""
    X = np.zeros((len(df), iv_emb.shape[1] + cl_emb.shape[1] + ph_emb.shape[1]))
    for i, (_, row) in enumerate(df.iterrows()):
        iv_vec = iv_emb.loc[row["iv1"]].values if row["iv1"] in iv_emb.index else np.zeros(iv_emb.shape[1])
        cl_vec = cl_emb.loc[row["cell_line"]].values if row["cell_line"] in cl_emb.index else np.zeros(cl_emb.shape[1])
        ph_vec = ph_emb.loc[row["phenotype"]].values if row["phenotype"] in ph_emb.index else np.zeros(ph_emb.shape[1])
        X[i] = np.concatenate([iv_vec, cl_vec, ph_vec])
    return X


# --- Model runners ---


def run_mean(train_df, val_df, **kwargs):
    """Predict mean training proportion per (cell_line, phenotype)."""
    mean_per_ct_tp = train_df.groupby(["cell_line", "phenotype"])["value"].mean()
    preds = val_df.copy()
    preds["pred"] = preds.apply(
        lambda r: mean_per_ct_tp.get((r["cell_line"], r["phenotype"]), 0.0), axis=1
    )
    return preds


def run_bootstrap(train_df, val_df, n_bootstrap=100, seed=42, **kwargs):
    """Bootstrap resample training perturbations, predict mean each time."""
    rng = np.random.default_rng(seed)
    train_perts = train_df[train_df["iv1"] != "negative_gene"]["iv1"].unique()

    # Collect bootstrap predictions
    all_preds = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(train_perts, size=len(train_perts), replace=True)
        boot_df = train_df[train_df["iv1"].isin(sampled) | (train_df["iv1"] == "negative_gene")]
        mean_per_ct_tp = boot_df.groupby(["cell_line", "phenotype"])["value"].mean()
        pred_vals = val_df.apply(
            lambda r: mean_per_ct_tp.get((r["cell_line"], r["phenotype"]), 0.0), axis=1
        )
        all_preds.append(pred_vals.values)

    preds = val_df.copy()
    all_preds = np.array(all_preds)
    preds["pred"] = all_preds.mean(axis=0)
    preds["pred_std"] = all_preds.std(axis=0)
    return preds


def run_catboost(train_df, val_df, iv_emb, cl_emb, ph_emb, **kwargs):
    """CatBoost regression on concatenated embeddings."""
    from catboost import CatBoostRegressor

    X_train = build_features(train_df, iv_emb, cl_emb, ph_emb)
    y_train = train_df["value"].values
    X_val = build_features(val_df, iv_emb, cl_emb, ph_emb)

    model = CatBoostRegressor(
        iterations=1000,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=3.0,
        random_seed=42,
        verbose=100,
        task_type="GPU" if kwargs.get("gpu", False) else "CPU",
        eval_metric="RMSE",
    )
    model.fit(X_train, y_train, eval_set=(X_val, val_df["value"].values), early_stopping_rounds=50)

    preds = val_df.copy()
    preds["pred"] = model.predict(X_val)
    return preds


def run_tabicl(train_df, val_df, iv_emb, cl_emb, ph_emb, **kwargs):
    """TabICL regression on concatenated embeddings."""
    from tabicl import TabICLRegressor

    X_train = build_features(train_df, iv_emb, cl_emb, ph_emb)
    y_train = train_df["value"].values
    X_val = build_features(val_df, iv_emb, cl_emb, ph_emb)

    model = TabICLRegressor(n_estimators=100, device="cuda")
    model.fit(X_train, y_train)

    preds = val_df.copy()
    preds["pred"] = model.predict(X_val)
    return preds


def run_tabpfn(train_df, val_df, iv_emb, cl_emb, ph_emb, **kwargs):
    """TabPFN regression on concatenated embeddings."""
    from tabpfn import TabPFNRegressor

    X_train = build_features(train_df, iv_emb, cl_emb, ph_emb)
    y_train = train_df["value"].values
    X_val = build_features(val_df, iv_emb, cl_emb, ph_emb)

    model = TabPFNRegressor(device="cuda", ignore_pretraining_limits=True)
    model.fit(X_train, y_train)

    preds = val_df.copy()
    preds["pred"] = model.predict(X_val)
    return preds


RUNNERS = {
    "mean": run_mean,
    "bootstrap": run_bootstrap,
    "catboost": run_catboost,
    "tabicl": run_tabicl,
    "tabpfn": run_tabpfn,
}


def main():
    parser = argparse.ArgumentParser(description="Train baselines on zscape zebrafish data")
    parser.add_argument("--model", type=str, required=True, choices=MODELS)
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fold = args.fold
    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT / args.model
    output_dir = output_dir / f"fold_{fold}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model: {args.model}, Fold: {fold}, Output: {output_dir}")

    # Load data
    splits_dir = DATA_DIR / "cv_splits"
    train_df = pd.read_csv(splits_dir / f"fold_{fold}_train.csv")
    val_df = pd.read_csv(splits_dir / f"fold_{fold}_val.csv")
    print(f"Train: {len(train_df)} rows, Val: {len(val_df)} rows")

    # Load embeddings for tabular models
    extra_kwargs = {"seed": args.seed}
    if args.model in ("catboost", "tabicl", "tabpfn"):
        print("Loading embeddings...")
        iv_emb, cl_emb, ph_emb = load_embeddings()
        extra_kwargs.update(iv_emb=iv_emb, cl_emb=cl_emb, ph_emb=ph_emb)
        print(f"  iv: {iv_emb.shape}, cl: {cl_emb.shape}, ph: {ph_emb.shape}")

    # Run model
    print(f"Running {args.model}...")
    preds = RUNNERS[args.model](train_df, val_df, **extra_kwargs)
    preds.to_csv(output_dir / "predictions.csv", index=False)
    print(f"Saved predictions: {len(preds)} rows")

    # Metrics
    print("Computing metrics...")
    per_cond, summary = compute_metrics(preds)
    per_cond.to_csv(output_dir / "metrics_per_condition.csv", index=False)
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)

    print("\n=== Results ===")
    for _, row in summary[summary["metric"].isin(["spearman", "r2"])].iterrows():
        print(f"  {row['metric']}: {row['mean']:.4f} ± {row['std']:.4f} (n={int(row['n_conditions'])})")

    print(f"\nAll outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
