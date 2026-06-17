"""Modality leave-one-out ablation figure (Appendix, Figure~\\ref{fig:modality_loo}).

2 x 2 grid: TabICL / TabPFN x Jurkat / RPE1 Essential. Each panel shows the
% change in relative MSE (top-20 DE) when one of the 6 top embedding
modalities is dropped, vs the full-modality baseline. Mean +/- SEM across
5 perturbation-disjoint folds.

Source: ``paper/tables/raw/modality_loo_raw.csv`` (refreshed by
``dump_raw_results.py`` from the ``modality_loo_perturbseq`` campaign).
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import swiftascmaps  # noqa: F401 — registers swift.* cmaps

PAPER = Path(__file__).resolve().parent.parent
RAW = PAPER / "tables" / "raw" / "modality_loo_raw.csv"
OUT_DIR = PAPER / "figures"

DATASETS = [
    ("nadig_jurkat", "Jurkat"),
    ("replogle_rpe1_essential_unfiltered", "RPE1 Essential"),
]
BACKENDS = ["TabICL", "TabPFN"]
LOO_LABELS = {
    "loo_no_esm": "ESM",
    "loo_no_biogpt": "BioGPT",
    "loo_no_funk": "CellProfiler",
    "loo_no_strhigh": "STRINGdb (high)",
    "loo_no_strmed": "STRINGdb (med)",
    "loo_no_crispr": "CRISPR effect",
}
METRIC = "paper_relative_mse_top20_de"

_cm = plt.get_cmap("swift.midnights")
_red = plt.get_cmap("swift.red")


def _load() -> dict:
    """Group raw rows by (backend, dataset, condition)."""
    out: dict = defaultdict(list)
    with open(RAW) as f:
        for r in csv.DictReader(f):
            try:
                v = float(r[METRIC])
            except (ValueError, TypeError, KeyError):
                continue
            out[(r["backend"], r["dataset"], r["condition"])].append(v)
    return out


def _mean(vals: list[float]) -> float:
    return float("nan") if not vals else sum(vals) / len(vals)


def _sem(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return math.sqrt(var) / math.sqrt(n)


def main() -> None:
    data = _load()
    fig, axes = plt.subplots(
        len(BACKENDS),
        len(DATASETS),
        figsize=(len(DATASETS) * 4.0, len(BACKENDS) * 2.7),
        sharex=False,
    )

    for r, backend in enumerate(BACKENDS):
        for c, (ds_key, ds_label) in enumerate(DATASETS):
            ax = axes[r, c]
            base_vals = data.get((backend, ds_key, "baseline"), [])
            base_mean = _mean(base_vals)

            entries = []
            for cond, label in LOO_LABELS.items():
                vals = data.get((backend, ds_key, cond), [])
                if not vals or math.isnan(base_mean):
                    continue
                # Per-fold % change so SEM reflects fold-to-fold variability,
                # not just baseline uncertainty.
                pct = [(v - base_mean) / base_mean * 100.0 for v in vals]
                entries.append((label, _mean(pct), _sem(pct)))
            # Sort by impact ascending → largest harmful drop on top
            entries.sort(key=lambda x: -x[1])

            y = np.arange(len(entries))
            means = [e[1] for e in entries]
            sems = [e[2] for e in entries]
            colors = [_red(0.45) if m > 0 else _cm(0.6) for m in means]

            ax.barh(
                y,
                means,
                xerr=sems,
                capsize=2.5,
                color=colors,
                edgecolor="#333333",
                linewidth=0.6,
                error_kw={"ecolor": "#444444", "linewidth": 0.7},
            )
            ax.axvline(0, color="#333333", linewidth=0.7)
            ax.set_yticks(y)
            ax.set_yticklabels([e[0] for e in entries], fontsize=8.5)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            ax.grid(axis="x", alpha=0.3, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", labelsize=8)
            # Invert so the largest-impact drop is at top
            ax.invert_yaxis()

            for yi, (_, m, _s) in enumerate(entries):
                offset = 0.1 if m >= 0 else -0.1
                ax.text(
                    m + offset,
                    yi,
                    f"{m:+.1f}%",
                    ha="left" if m >= 0 else "right",
                    va="center",
                    fontsize=7.5,
                    color="#333333",
                )

            if r == 0:
                ax.set_title(ds_label, fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{backend}\nDropped modality", fontsize=9)
            if r == len(BACKENDS) - 1:
                ax.set_xlabel(r"$\Delta$ rel. MSE vs full set (\%)", fontsize=9)

            # Pad x-limits so value labels don't get clipped
            span = max(abs(min(means)), abs(max(means)))
            ax.set_xlim(-span * 1.4 - 0.5, span * 1.4 + 0.5)

    fig.tight_layout(h_pad=0.6, w_pad=1.0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        path = OUT_DIR / f"modality_loo.{fmt}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
