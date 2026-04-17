"""Regenerate the context-cell-count sweep figure for the openproblems 2k HVG benchmark.

Reads subsample cell-eval (``openproblems_hvg2k/cell_eval_subsample``) and the
full run cell-eval (``openproblems_hvg2k/cell_eval``) as the 1.0 anchor.
Plots Pearson-$\Delta$, DE Spearman, direction match, DE recall, discrimination,
and energy-distance vs. fraction for TabICL/CatBoost/TabPFN (OT) and STACK.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import swiftascmaps  # noqa: F401

_cm = plt.get_cmap("swift.midnights")

COLORS = {
    "TabICL (OT)": _cm(0.05),
    "CatBoost (OT)": _cm(0.65),
    "TabPFN (OT)": _cm(0.5),
    "STACK": _cm(0.35),
}

MARKERS = {
    "TabICL (OT)": "o",
    "CatBoost (OT)": "D",
    "TabPFN (OT)": "^",
    "STACK": "s",
}

MODEL_ORDER = ["TabICL (OT)", "CatBoost (OT)", "TabPFN (OT)", "STACK"]

METRICS = [
    ("pearson_delta", r"Pearson $\Delta$"),
    ("de_spearman_sig", "DE Spearman"),
    ("de_direction_match", "Direction Match"),
    ("de_sig_genes_recall", "DE Recall"),
    ("discrimination_score_cosine", "Discrimination"),
    ("pearson_edistance", "E-distance"),
]

BASE = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems_hvg2k")


def _norm(m: str) -> str:
    if "TabPFN" in m:
        return "TabPFN (OT)"
    if "TabICL" in m:
        return "TabICL (OT)"
    if "CatBoost" in m:
        return "CatBoost (OT)"
    if "STACK" in m:
        return "STACK"
    return m


def load_data() -> pd.DataFrame:
    df_sub = pd.read_csv(BASE / "cell_eval_subsample" / "all_agg_results.csv")
    df_sub = df_sub[df_sub["statistic"] == "mean"].copy()

    df_full = pd.read_csv(BASE / "cell_eval" / "all_agg_results.csv")
    df_full = df_full[df_full["statistic"] == "mean"].copy()
    df_full["fraction"] = 1.0
    df_full = df_full[~df_full["model"].str.contains("NN", na=False)]

    df = pd.concat([df_sub, df_full], ignore_index=True)
    df["model_label"] = df["model"].map(_norm)
    df = df[df["model_label"].isin(MODEL_ORDER)]
    return df


def make_figure(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.flatten()

    for ax, (metric, title) in zip(axes, METRICS):
        for model in MODEL_ORDER:
            sub = df[df["model_label"] == model]
            if sub.empty:
                continue
            agg = sub.groupby("fraction")[metric].agg(["mean", "std", "count"]).sort_index()
            sem = agg["std"] / np.sqrt(agg["count"])

            ax.plot(
                agg.index, agg["mean"],
                marker=MARKERS[model], color=COLORS[model],
                linewidth=2, markersize=6, label=model, zorder=3,
            )
            ax.fill_between(
                agg.index,
                agg["mean"] - sem,
                agg["mean"] + sem,
                alpha=0.2, color=COLORS[model],
            )

        ax.set_title(f"{title} " + r"$\uparrow$", fontsize=11, fontweight="bold")
        ax.set_xlabel("Fraction of context cells", fontsize=9)
        ax.set_xticks([0.1, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["10%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    axes[0].legend(fontsize=9, loc="best", framealpha=0.9)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df)} rows, fractions: {sorted(df['fraction'].unique())}, "
          f"models: {sorted(df['model_label'].unique())}")
    fig = make_figure(df)
    out = Path(__file__).resolve().parent.parent / "figures"
    for fmt in ("pdf", "png"):
        p = out / f"context_sweep.{fmt}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"Saved: {p}")
    plt.close(fig)
