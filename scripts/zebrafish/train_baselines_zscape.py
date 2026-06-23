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

MODELS = [
    "mean",
    "bootstrap",
    "catboost",
    "tabicl",
    "tabpfn",
    "catboost_mv",
    "tabicl_mv",
    "tabpfn_mv",
]
MV_DX = 32
MV_DY = 32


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
        iv_vec = (
            iv_emb.loc[row["iv1"]].values
            if row["iv1"] in iv_emb.index
            else np.zeros(iv_emb.shape[1])
        )
        cl_vec = (
            cl_emb.loc[row["cell_line"]].values
            if row["cell_line"] in cl_emb.index
            else np.zeros(cl_emb.shape[1])
        )
        ph_vec = (
            ph_emb.loc[row["phenotype"]].values
            if row["phenotype"] in ph_emb.index
            else np.zeros(ph_emb.shape[1])
        )
        X[i] = np.concatenate([iv_vec, cl_vec, ph_vec])
    return X


# --- Model runners ---


def _ct_tp_mean_with_fallback(df: pd.DataFrame):
    """Return a function that maps (cell_line, phenotype) → mean value.

    Falls back to the per-cell_line mean (marginalised over timepoints)
    when (cell_line, phenotype) has no training rows. Needed for the
    timepoint-strict split where the held-out timepoint has zero train
    rows; the prior implementation defaulted to 0.0 → constant prediction
    → undefined Spearman.
    """
    mean_ct_tp = df.groupby(["cell_line", "phenotype"])["value"].mean()
    mean_ct = df.groupby("cell_line")["value"].mean()
    overall = df["value"].mean()

    def lookup(cell_line, phenotype):
        v = mean_ct_tp.get((cell_line, phenotype))
        if v is not None:
            return v
        return mean_ct.get(cell_line, overall)

    return lookup


def run_mean(train_df, val_df, **kwargs):
    """Predict mean training proportion per (cell_line, phenotype)."""
    lookup = _ct_tp_mean_with_fallback(train_df)
    preds = val_df.copy()
    preds["pred"] = preds.apply(
        lambda r: lookup(r["cell_line"], r["phenotype"]), axis=1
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
        boot_df = train_df[
            train_df["iv1"].isin(sampled) | (train_df["iv1"] == "negative_gene")
        ]
        lookup = _ct_tp_mean_with_fallback(boot_df)
        pred_vals = val_df.apply(
            lambda r, lookup=lookup: lookup(r["cell_line"], r["phenotype"]), axis=1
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
    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, val_df["value"].values),
        early_stopping_rounds=50,
    )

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


# --- Multi-output variants (predict full 98-dim cell-type proportion vector) ---
# Each row in the pivoted format is one (perturbation, timepoint) condition; X
# drops the cell-state embedding (we predict all cell types jointly) and uses
# only iv_emb + ph_emb. PCA(X→d_x) and PCA(Y→d_y) regularise the small-n,
# high-d regime (~70 train conditions vs 398 features and 98 outputs).


def _pivot_to_mv(df: pd.DataFrame, cell_types: list[str]) -> pd.DataFrame:
    """Pivot row-wise df to (iv1, phenotype) × cell_line, fill missing with 0."""
    pivot = df.pivot_table(
        index=["iv1", "phenotype"],
        columns="cell_line",
        values="value",
        observed=True,
    )
    return pivot.reindex(columns=cell_types).fillna(0.0)


def _build_mv_features(index, iv_emb, ph_emb) -> np.ndarray:
    iv_dim, ph_dim = iv_emb.shape[1], ph_emb.shape[1]
    rows = []
    for iv1, ph in index:
        iv = iv_emb.loc[iv1].values if iv1 in iv_emb.index else np.zeros(iv_dim)
        ps = ph_emb.loc[ph].values if ph in ph_emb.index else np.zeros(ph_dim)
        rows.append(np.concatenate([iv, ps]))
    return np.asarray(rows, dtype=np.float32)


def _run_mv(train_df, val_df, iv_emb, ph_emb, fit_predict, d_x=MV_DX, d_y=MV_DY):
    """PCA(X)+PCA(Y) decomposed multi-output regression scaffold.

    `fit_predict(Xp_train, Yp_train, Xp_val) -> Yp_val` does the actual
    regression in the joint (d_x → d_y) PCA space.
    """
    from sklearn.decomposition import PCA

    cell_types = sorted(set(train_df["cell_line"]).union(val_df["cell_line"]))
    train_pv = _pivot_to_mv(train_df, cell_types)
    val_pv = _pivot_to_mv(val_df, cell_types)

    X_tr = _build_mv_features(train_pv.index, iv_emb, ph_emb)
    X_va = _build_mv_features(val_pv.index, iv_emb, ph_emb)
    Y_tr = train_pv.values

    n_x = max(1, min(d_x, X_tr.shape[0] - 1, X_tr.shape[1]))
    n_y = max(1, min(d_y, Y_tr.shape[0] - 1, Y_tr.shape[1]))
    pca_x = PCA(n_components=n_x).fit(X_tr)
    pca_y = PCA(n_components=n_y).fit(Y_tr)
    Xp_tr, Xp_va = pca_x.transform(X_tr), pca_x.transform(X_va)
    Yp_tr = pca_y.transform(Y_tr)
    print(
        f"  PCA: d_x={n_x}, d_y={n_y}, expl-var-x={pca_x.explained_variance_ratio_.sum():.3f}, "
        f"expl-var-y={pca_y.explained_variance_ratio_.sum():.3f}"
    )

    Yp_va = fit_predict(Xp_tr, Yp_tr, Xp_va)
    Y_va_pred = pca_y.inverse_transform(Yp_va)

    pred_pv = pd.DataFrame(Y_va_pred, index=val_pv.index, columns=cell_types)
    preds = val_df.copy()
    preds["pred"] = preds.apply(
        lambda r: pred_pv.loc[(r["iv1"], r["phenotype"]), r["cell_line"]],
        axis=1,
    )
    return preds


def run_catboost_mv(train_df, val_df, iv_emb, cl_emb, ph_emb, **kwargs):
    """Multi-output CatBoost via MultiRMSE on PCA-decomposed targets."""
    from catboost import CatBoostRegressor

    def fp(Xp_tr, Yp_tr, Xp_va):
        m = CatBoostRegressor(
            iterations=1000,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=3.0,
            random_seed=42,
            verbose=False,
            loss_function="MultiRMSE",
        )
        m.fit(Xp_tr, Yp_tr)
        return m.predict(Xp_va)

    return _run_mv(train_df, val_df, iv_emb, ph_emb, fp)


def run_tabicl_mv(train_df, val_df, iv_emb, cl_emb, ph_emb, **kwargs):
    """Multi-output TabICL via per-PCA-component fit."""
    from tabicl import TabICLRegressor

    def fp(Xp_tr, Yp_tr, Xp_va):
        Yp_va = np.zeros((Xp_va.shape[0], Yp_tr.shape[1]), dtype=np.float32)
        for k in range(Yp_tr.shape[1]):
            m = TabICLRegressor(n_estimators=8, device="cuda", random_state=42)
            m.fit(Xp_tr, Yp_tr[:, k])
            Yp_va[:, k] = m.predict(Xp_va)
        return Yp_va

    return _run_mv(train_df, val_df, iv_emb, ph_emb, fp)


def run_tabpfn_mv(train_df, val_df, iv_emb, cl_emb, ph_emb, **kwargs):
    """Multi-output TabPFN via per-PCA-component fit."""
    from tabpfn import TabPFNRegressor

    def fp(Xp_tr, Yp_tr, Xp_va):
        Yp_va = np.zeros((Xp_va.shape[0], Yp_tr.shape[1]), dtype=np.float32)
        for k in range(Yp_tr.shape[1]):
            m = TabPFNRegressor(
                device="cuda", ignore_pretraining_limits=True, random_state=42
            )
            m.fit(Xp_tr, Yp_tr[:, k])
            Yp_va[:, k] = m.predict(Xp_va)
        return Yp_va

    return _run_mv(train_df, val_df, iv_emb, ph_emb, fp)


RUNNERS = {
    "mean": run_mean,
    "bootstrap": run_bootstrap,
    "catboost": run_catboost,
    "tabicl": run_tabicl,
    "tabpfn": run_tabpfn,
    "catboost_mv": run_catboost_mv,
    "tabicl_mv": run_tabicl_mv,
    "tabpfn_mv": run_tabpfn_mv,
}


def main():
    parser = argparse.ArgumentParser(
        description="Train baselines on zscape zebrafish data"
    )
    parser.add_argument("--model", type=str, required=True, choices=MODELS)
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--splits-dir",
        type=str,
        default=str(DATA_DIR / "cv_splits"),
        help="Directory containing fold_{N}_train.csv / fold_{N}_val.csv",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fold = args.fold
    output_dir = (
        Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT / args.model
    )
    output_dir = output_dir / f"fold_{fold}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model: {args.model}, Fold: {fold}, Output: {output_dir}")

    # Load data
    splits_dir = Path(args.splits_dir)
    train_df = pd.read_csv(splits_dir / f"fold_{fold}_train.csv")
    val_df = pd.read_csv(splits_dir / f"fold_{fold}_val.csv")
    print(f"Train: {len(train_df)} rows, Val: {len(val_df)} rows")

    # Load embeddings for tabular models
    extra_kwargs = {"seed": args.seed}
    if args.model in (
        "catboost",
        "tabicl",
        "tabpfn",
        "catboost_mv",
        "tabicl_mv",
        "tabpfn_mv",
    ):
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
        print(
            f"  {row['metric']}: {row['mean']:.4f} ± {row['std']:.4f} (n={int(row['n_conditions'])})"
        )

    print(f"\nAll outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
