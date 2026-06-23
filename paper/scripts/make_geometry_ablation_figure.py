"""Output-space decomposition ablation figure (Appendix).

Replaces the older ``make_geometry_ablation_table.py`` and the still-older
``make_decomposition_comparison.py`` PCA-vs-NMF/ICA bar chart.

Source:
  - 5 alternative decompositions: ``paper/tables/raw/geometry_ablation_raw.csv``
    (refreshed by ``dump_raw_results.py`` from ``tfm_decomp_ablation/``).
  - PCA baseline (reused): ``paper/tables/raw/pseudobulk_perturbseq_raw.csv``
    (TabICL / TabPFN rows on HepG2 / Jurkat / RPE1 Essential).

Layout: 2 rows (TabICL, TabPFN) x 3 cols (HepG2, Jurkat, RPE1 Ess.). Each
panel shows 6 bars (one per decomposition) with mean cosine(top-20 DE)
+/- SEM across folds. A horizontal dashed line marks the PCA baseline.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import swiftascmaps  # noqa: F401 — registers swift cmaps

PAPER = Path(__file__).resolve().parent.parent
RAW = PAPER / "tables" / "raw"
OUT_DIR = PAPER / "figures"

DATASETS = [
    ("nadig_hepg2", "HepG2"),
    ("nadig_jurkat", "Jurkat"),
    ("replogle_rpe1_essential_unfiltered", "RPE1 Ess."),
]
MODELS = ["TabICL", "TabPFN"]
DECOMPS = [
    ("pca", "PCA\n(baseline)"),
    ("pca_random_rot", "PCA +\nrandom rot."),
    ("ica", "ICA"),
    ("nmf", "NMF"),
    ("gaussian_projection", "Gaussian\nproj."),
    ("pca_tail", "PCA tail"),
]
METRIC = "paper_cosine_top20_de"

# Color encoding — PCA family in midnights blue, NMF in red (positive shift),
# subspace-breakers in muted earth tones.
_mid = plt.get_cmap("swift.midnights")
_red = plt.get_cmap("swift.red")
_folk = plt.get_cmap("swift.folklore")
DECOMP_COLORS = {
    "pca": _mid(0.05),
    "pca_random_rot": _mid(0.30),
    "ica": _mid(0.55),
    "nmf": _red(0.45),
    "gaussian_projection": _folk(0.70),
    "pca_tail": _folk(0.50),
}


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(vals) / n
    if n < 2:
        return m, float("nan")
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return m, math.sqrt(var) / math.sqrt(n)


def _load(csv_path: Path, key_fn, val_col: str) -> dict:
    """Group values by `key_fn(row)`."""
    out: dict = defaultdict(list)
    if not csv_path.exists():
        return out
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            try:
                v = float(r[val_col])
            except (KeyError, ValueError, TypeError):
                continue
            key = key_fn(r)
            if key is not None:
                out[key].append(v)
    return out


def _alt_key(r: dict) -> tuple | None:
    return (r["backend"], r["dataset"], r["y_decomposition"])


def _pca_key(r: dict) -> tuple | None:
    if r["model"] not in MODELS:
        return None
    if not any(r["dataset"] == ds for ds, _ in DATASETS):
        return None
    return (r["model"], r["dataset"], "pca")


def main() -> None:
    alt = _load(RAW / "geometry_ablation_raw.csv", _alt_key, METRIC)
    pca = _load(RAW / "pseudobulk_perturbseq_raw.csv", _pca_key, METRIC)
    cells = {**alt, **pca}

    fig, axes = plt.subplots(
        len(MODELS),
        len(DATASETS),
        figsize=(len(DATASETS) * 2.6, len(MODELS) * 2.7),
        sharey=True,
    )

    for r, model in enumerate(MODELS):
        for c, (ds_key, ds_label) in enumerate(DATASETS):
            ax = axes[r, c]
            xs = np.arange(len(DECOMPS))
            means, sems, colors = [], [], []
            for d_key, _ in DECOMPS:
                m, s = _mean_sem(cells.get((model, ds_key, d_key), []))
                means.append(m)
                sems.append(0.0 if math.isnan(s) else s)
                colors.append(DECOMP_COLORS[d_key])

            bars = ax.bar(
                xs,
                means,
                yerr=sems,
                capsize=2.5,
                color=colors,
                edgecolor="#333333",
                linewidth=0.6,
                error_kw={"ecolor": "#444444", "linewidth": 0.8},
            )
            # PCA baseline reference line
            base = means[0] if not math.isnan(means[0]) else None
            if base is not None:
                ax.axhline(
                    base,
                    color=DECOMP_COLORS["pca"],
                    linestyle="--",
                    linewidth=0.7,
                    alpha=0.7,
                    zorder=0,
                )

            # value labels above each bar
            for b, m in zip(bars, means):
                if math.isnan(m):
                    continue
                offset = 0.015 if m >= 0 else -0.025
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    m + offset,
                    f"{m:.2f}",
                    ha="center",
                    va="bottom" if m >= 0 else "top",
                    fontsize=6.5,
                    color="#333333",
                )

            ax.axhline(0, color="#999999", linewidth=0.5)
            ax.set_xticks(xs)
            if r == len(MODELS) - 1:
                ax.set_xticklabels(
                    [lbl for _, lbl in DECOMPS], rotation=35, ha="right", fontsize=7
                )
            else:
                ax.set_xticklabels([])
            if r == 0:
                ax.set_title(ds_label, fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(
                    f"{model}\nCosine sim. (top-20 DE) $\\uparrow$", fontsize=8.5
                )
            ax.tick_params(axis="y", labelsize=7)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            ax.grid(axis="y", alpha=0.3, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.set_ylim(-0.05, 0.78)

    fig.tight_layout(h_pad=0.6, w_pad=0.4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        path = OUT_DIR / f"geometry_ablation.{fmt}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)

    # Console summary of mean Δ vs pca
    deltas = defaultdict(list)
    for model in MODELS:
        for ds_key, _ in DATASETS:
            base, _ = _mean_sem(cells.get((model, ds_key, "pca"), []))
            if math.isnan(base):
                continue
            for d_key, _ in DECOMPS:
                if d_key == "pca":
                    continue
                m, _ = _mean_sem(cells.get((model, ds_key, d_key), []))
                if not math.isnan(m):
                    deltas[d_key].append(m - base)
    print("\nMean Δ vs PCA (cosine, 6 model×dataset rows):")
    for d_key, _ in DECOMPS[1:]:
        v = sum(deltas[d_key]) / max(len(deltas[d_key]), 1)
        sign = "+" if v >= 0 else ""
        print(f"  {d_key:>22}: {sign}{v:.3f}")


if __name__ == "__main__":
    main()
