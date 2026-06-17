"""Per-timepoint zscape results under strict timepoint holdout.

Each fold holds out one timepoint, so fold metrics directly map to per-timepoint
generalisation performance: fold 0 = 18 hpf held out, fold 1 = 24, fold 2 = 36,
fold 3 = 48, fold 4 = 72.

Produces two figures:
  - ``figures/zscape_per_timepoint.{pdf,png}`` — main text, R² only.
    Left: line plot per timepoint. Right: boxplot of R² across timepoints
    per model (colours act as the legend). Y-axis cut to 0.4 to remove
    white space.
  - ``figures/zscape_per_timepoint_pearson.{pdf,png}`` — appendix, Pearson
    counterpart with the same layout.

Reads from local CSVs only:
  - paper/tables/raw/zscape_per_fold_pearson_raw.csv  (per-fold mean Pearson)
  - paper/tables/raw/zscape_raw.csv                   (per-fold spearman / r2)
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _palette import MODEL_COLORS, MODEL_MARKERS

RAW = Path(__file__).resolve().parent.parent / "tables" / "raw"
TIMEPOINTS = [18, 24, 36, 48, 72]

MODEL_ORDER = ["Mean Baseline", "CatBoost", "TabICL", "TabPFN", "Prophet"]


def load_per_fold() -> pd.DataFrame:
    """Build a long-form (model, tp, metric, value) frame from the raw CSVs."""
    rows = []
    with open(RAW / "zscape_per_fold_pearson_raw.csv") as f:
        for r in csv.DictReader(f):
            try:
                rows.append(
                    {
                        "model": r["model"],
                        "tp": int(r["timepoint_held_out"]),
                        "metric": "pearson",
                        "value": float(r["pearson_mean"]),
                    }
                )
            except (TypeError, ValueError, KeyError):
                continue
    with open(RAW / "zscape_raw.csv") as f:
        for r in csv.DictReader(f):
            if r.get("metric") != "r2":
                continue
            try:
                rows.append(
                    {
                        "model": r["model"],
                        "tp": int(r["timepoint_held_out"]),
                        "metric": "r2",
                        "value": float(r["mean"]),
                    }
                )
            except (TypeError, ValueError, KeyError):
                continue
    return pd.DataFrame(rows)


def make_figure(
    df: pd.DataFrame, metric: str, label: str, ymin: float | None = None
) -> plt.Figure:
    """Compact two-panel figure: side boxplot (left) + line plot (right).

    Models share colour with their boxplot, so no legend is needed.
    """
    fig, (ax_box, ax_line) = plt.subplots(
        1,
        2,
        figsize=(4.4, 2.0),
        gridspec_kw={"width_ratios": [1.0, 2.5], "wspace": 0.12},
        sharey=True,
    )

    # ── line plot ───────────────────────────────────────────────────────
    for model in MODEL_ORDER:
        sub = df[(df.model == model) & (df.metric == metric)].sort_values("tp")
        if sub.empty:
            continue
        ax_line.plot(
            sub.tp,
            sub.value,
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            linewidth=1.4,
            markersize=4.5,
            zorder=3,
        )

    ax_line.set_xlabel("Held-out timepoint (hpf)", fontsize=9)
    ax_line.set_xticks(TIMEPOINTS)
    ax_line.axhline(0, color="grey", linewidth=0.5, linestyle="--", alpha=0.5)
    ax_line.grid(axis="y", alpha=0.25, linewidth=0.4)
    for spine in ("top", "right"):
        ax_line.spines[spine].set_visible(False)
    ax_line.tick_params(labelsize=7.5)
    if ymin is not None:
        ax_line.set_ylim(bottom=ymin)

    # ── side boxplot (one box per model, 5 timepoint values each) ───────
    box_data = []
    box_models = []
    for model in MODEL_ORDER:
        vals = df[(df.model == model) & (df.metric == metric)]["value"].values
        if len(vals) > 0:
            box_data.append(vals)
            box_models.append(model)

    bp = ax_box.boxplot(
        box_data,
        positions=np.arange(len(box_models)),
        widths=0.6,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 1.4},
        whiskerprops={"color": "#555555", "linewidth": 0.7},
        capprops={"color": "#555555", "linewidth": 0.7},
    )
    for patch, model in zip(bp["boxes"], box_models):
        patch.set_facecolor(MODEL_COLORS[model])
        patch.set_edgecolor("#333333")
        patch.set_linewidth(0.6)
        patch.set_alpha(0.85)
    # Overlay individual timepoint markers
    rng = np.random.default_rng(0)
    for i, (vals, _model) in enumerate(zip(box_data, box_models)):
        jitter = rng.uniform(-0.10, 0.10, size=len(vals))
        ax_box.scatter(
            i + jitter,
            vals,
            s=10,
            color="white",
            edgecolors="#333333",
            linewidths=0.5,
            zorder=5,
            alpha=0.9,
        )

    ax_box.set_xticks(np.arange(len(box_models)))
    short = {
        "Mean Baseline": "Mean",
        "CatBoost": "CatBoost",
        "TabICL": "TabICL",
        "TabPFN": "TabPFN",
        "Prophet": "Prophet",
    }
    ax_box.set_xticklabels(
        [short[m] for m in box_models], rotation=35, ha="right", fontsize=7.5
    )
    for spine in ("top", "right"):
        ax_box.spines[spine].set_visible(False)
    ax_box.grid(axis="y", alpha=0.25, linewidth=0.4)
    ax_box.tick_params(labelsize=7.5)
    ax_box.set_ylabel(label + r" $\uparrow$", fontsize=9)
    if ymin is not None:
        ax_box.set_ylim(bottom=ymin)
    ax_box.axhline(0, color="grey", linewidth=0.5, linestyle="--", alpha=0.5)

    fig.tight_layout()
    return fig


def _save(fig: plt.Figure, name: str) -> None:
    out = Path(__file__).resolve().parent.parent / "figures"
    out.mkdir(exist_ok=True)
    for fmt in ("pdf", "png"):
        p = out / f"{name}.{fmt}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"Saved: {p}")


if __name__ == "__main__":
    df = load_per_fold()
    print(
        df.pivot_table(index="model", columns=["metric", "tp"], values="value")
        .reindex(MODEL_ORDER)
        .round(3)
    )

    # Main figure: R² only, y-axis cut at 0.2 (keeps every learned-model data
    # point visible — the lowest is CatBoost / TabICL at 18 hpf around 0.24 —
    # while removing white space; Mean baseline 18-hpf R²≈-0.49 drops below).
    fig_r2 = make_figure(df, metric="r2", label=r"$R^2$", ymin=0.2)
    _save(fig_r2, "zscape_per_timepoint")
    plt.close(fig_r2)

    # Appendix figure: Pearson counterpart, same layout
    fig_pe = make_figure(df, metric="pearson", label="Pearson", ymin=0.3)
    _save(fig_pe, "zscape_per_timepoint_pearson")
    plt.close(fig_pe)
