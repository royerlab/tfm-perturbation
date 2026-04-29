"""Per-timepoint zscape results under strict timepoint holdout.

Each fold holds out one timepoint, so fold metrics directly map to per-timepoint
generalisation performance: fold 0 = 18 hpf held out, fold 1 = 24, fold 2 = 36,
fold 3 = 48, fold 4 = 72.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from _palette import MODEL_COLORS, MODEL_MARKERS

RESULTS = Path("/hpc/projects/icd.fast.ops/multpert/zscape/results_timepoint_strict")
TIMEPOINTS = [18, 24, 36, 48, 72]

MODEL_ORDER = ["Mean Baseline", "CatBoost", "TabICL", "TabPFN", "Prophet"]
MODEL_DIRS = {
    "Mean Baseline": "mean",
    "CatBoost": "catboost_mv",
    "TabICL": "tabicl_mv",
    "TabPFN": "tabpfn_mv",
    "Prophet": "prophet",
}

METRICS = [("pearson", "Pearson", True), ("r2", r"$R^2$", True)]


def _per_fold_metric(pred_df: pd.DataFrame) -> tuple[float, float]:
    """Mean Pearson and R² across (iv1, phenotype) conditions in a fold."""
    pearsons, r2s = [], []
    for _, grp in pred_df.groupby(["iv1", "phenotype"]):
        true, pred = grp["value"].values, grp["pred"].values
        if np.var(true) > 0 and np.var(pred) > 0:
            pearsons.append(pearsonr(true, pred)[0])
        if np.var(true) > 0:
            r2s.append(r2_score(true, pred))
    return float(np.nanmean(pearsons)) if pearsons else np.nan, \
           float(np.nanmean(r2s)) if r2s else np.nan


def load_per_fold():
    rows = []
    for label, sub in MODEL_DIRS.items():
        for f, tp in enumerate(TIMEPOINTS):
            p = RESULTS / sub / f"fold_{f}" / "predictions.csv"
            if not p.exists():
                continue
            preds = pd.read_csv(p)
            pe, r2 = _per_fold_metric(preds)
            rows.append({"model": label, "tp": tp, "metric": "pearson", "value": pe})
            rows.append({"model": label, "tp": tp, "metric": "r2", "value": r2})
    return pd.DataFrame(rows)


def make_figure(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, len(METRICS), figsize=(6.6, 2.2), sharex=True)
    for ax, (metric, label, higher_better) in zip(axes, METRICS):
        for model in MODEL_ORDER:
            sub = df[(df.model == model) & (df.metric == metric)].sort_values("tp")
            if sub.empty:
                continue
            ax.plot(sub.tp, sub.value,
                    color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                    linewidth=1.4, markersize=4.5, label=model, zorder=3)
        arrow = r" $\uparrow$" if higher_better else r" $\downarrow$"
        ax.set_ylabel(label + arrow, fontsize=9)
        ax.set_xlabel("Held-out timepoint (hpf)", fontsize=9)
        ax.set_xticks(TIMEPOINTS)
        ax.axhline(0, color="grey", linewidth=0.5, linestyle="--", alpha=0.5)
        ax.grid(axis="y", alpha=0.25, linewidth=0.4)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(labelsize=7.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(MODEL_ORDER),
               fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.04),
               handlelength=1.5, columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=[0, 0.04, 1, 1], w_pad=1.0)
    return fig


if __name__ == "__main__":
    df = load_per_fold()
    print(df.pivot_table(index="model", columns=["metric", "tp"], values="value")
            .reindex(MODEL_ORDER).round(3))
    fig = make_figure(df)
    out = Path(__file__).resolve().parent.parent / "figures"
    out.mkdir(exist_ok=True)
    for fmt in ("pdf", "png"):
        p = out / f"zscape_per_timepoint.{fmt}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"Saved: {p}")
