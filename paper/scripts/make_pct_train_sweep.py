"""Regenerate pct_train sweep figure (Figure 6).

Reads ``paper/tables/raw/pct_train_sweep_raw.csv`` only — no cluster paths,
so the figure regenerates purely from in-repo artefacts. To refresh the CSV
itself, rerun ``paper/scripts/dump_raw_results.py``.
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _palette import MODEL_COLORS, MODEL_MARKERS

MODEL_ORDER = ["TabICL", "TabPFN", "PRESAGE", "CatBoost"]
COLORS = {m: MODEL_COLORS[m] for m in MODEL_ORDER}
MARKERS = {m: MODEL_MARKERS[m] for m in MODEL_ORDER}

RAW_CSV = (
    Path(__file__).resolve().parent.parent
    / "tables"
    / "raw"
    / "pct_train_sweep_raw.csv"
)

DATASETS = [
    "nadig_hepg2",
    "nadig_jurkat",
    "replogle_k562_essential_unfiltered",
    "replogle_k562_gw",
    "replogle_rpe1_essential_unfiltered",
]

DATASET_DISPLAY = {
    "nadig_hepg2": "Nadig HepG2",
    "nadig_jurkat": "Nadig Jurkat",
    "replogle_k562_essential_unfiltered": "Replogle K562\nEssential",
    "replogle_k562_gw": "Replogle K562 GW",
    "replogle_rpe1_essential_unfiltered": "Replogle RPE1\nEssential",
}

METRICS = [
    ("paper_relative_mse_top20_de", "Rel. MSE (top-20 DE)", True),
    ("paper_cosine_top20_de", "Cosine Sim. (top-20 DE)", False),
    ("paper_phenocopy_auroc", "Phenocopy AUROC", False),
    ("paper_phenocopy_recall_at_10", "Phenocopy Recall@10", False),
]

FRACTIONS = [0.25, 0.5, 0.75, 1.0]


# ── Data loading ─────────────────────────────────────────────────────────────


def load_data() -> dict:
    """Returns {model: {dataset: {fraction: {metric: [values]}}}} from raw CSV."""
    data: dict = {
        m: {d: {f: defaultdict(list) for f in FRACTIONS} for d in DATASETS}
        for m in MODEL_ORDER
    }
    with open(RAW_CSV) as f:
        for r in csv.DictReader(f):
            model = r["model"]
            dataset = r["dataset"]
            try:
                pct = round(float(r["pct_train"]), 2)
            except (KeyError, TypeError, ValueError):
                continue
            if model not in MODEL_ORDER or dataset not in DATASETS:
                continue
            if pct not in FRACTIONS:
                continue
            for mk, _, _ in METRICS:
                v = r.get(mk)
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                data[model][dataset][pct][mk].append(fv)
    return data


# ── Plot ─────────────────────────────────────────────────────────────────────


def make_figure(data: dict) -> plt.Figure:
    n_metrics = len(METRICS)
    n_datasets = len(DATASETS)

    fig, axes = plt.subplots(
        n_metrics,
        n_datasets,
        figsize=(n_datasets * 3.4, n_metrics * 2.8),
        sharey="row",
    )

    for row, (mk, label, lower_better) in enumerate(METRICS):
        for col, ds in enumerate(DATASETS):
            ax = axes[row, col]
            for model in MODEL_ORDER:
                fracs = []
                means = []
                stds = []
                for frac in FRACTIONS:
                    vals = data[model][ds].get(frac, {}).get(mk, [])
                    if vals:
                        fracs.append(frac)
                        means.append(np.mean(vals))
                        stds.append(np.std(vals))
                if fracs:
                    m_arr = np.array(means)
                    s_arr = np.array(stds)
                    ax.plot(
                        fracs,
                        m_arr,
                        marker=MARKERS[model],
                        color=COLORS[model],
                        linewidth=2,
                        markersize=5,
                        label=model,
                        zorder=3,
                    )
                    ax.fill_between(
                        fracs,
                        m_arr - s_arr,
                        m_arr + s_arr,
                        alpha=0.15,
                        color=COLORS[model],
                    )

            ax.set_xticks(FRACTIONS)
            if row == n_metrics - 1:
                ax.set_xticklabels(["25%", "50%", "75%", "100%"], fontsize=8)
                ax.set_xlabel("Training data", fontsize=9)
            else:
                ax.set_xticklabels([])

            if row == 0:
                ax.set_title(DATASET_DISPLAY[ds], fontsize=9, fontweight="bold")

            if col == 0:
                arrow = r" $\downarrow$" if lower_better else r" $\uparrow$"
                ax.set_ylabel(label + arrow, fontsize=9)

            ax.grid(axis="y", alpha=0.3, linewidth=0.5)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            ax.tick_params(axis="y", labelsize=7)

    # Single legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(MODEL_ORDER),
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


if __name__ == "__main__":
    print(f"Loading from {RAW_CSV}...")
    data = load_data()

    # Summary
    for model in MODEL_ORDER:
        for ds in DATASETS:
            n = {
                f: len(data[model][ds][f].get("paper_relative_mse_top20_de", []))
                for f in FRACTIONS
            }
            if any(v == 0 for v in n.values()):
                print(f"  WARNING: {model}/{ds}: {n}")

    print("Creating figure...")
    fig = make_figure(data)
    out = Path(__file__).resolve().parent.parent / "figures"
    for fmt in ("pdf", "png"):
        p = out / f"pct_train_sweep.{fmt}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"Saved: {p}")
    plt.close(fig)
