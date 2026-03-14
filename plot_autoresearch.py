#!/usr/bin/env python
"""Plot Autoresearch Progress: running best MSE across experiments."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

# --- Config ---
TSV_PATH = Path(__file__).parent / "autoresearch_results.tsv"
KEPT_STATUSES = {"baseline", "keep"}

# --- Load & filter ---
df = pd.read_csv(TSV_PATH, sep="\t")
df = df[(df["status"] != "crash") & (df["val_mse_top20"] > 0)].copy()
df = df.sort_values("id").reset_index(drop=True)

kept = df[df["status"].isin(KEPT_STATUSES)].copy()
discarded = df[df["status"] == "discard"]

# --- Running best (Pareto frontier) ---
vals = kept["val_mse_top20"].values
running_min = np.minimum.accumulate(vals)
is_new_best = np.concatenate([[True], vals[1:] < running_min[:-1]])
pareto = kept[is_new_best]

# --- Plot ---
sns.set_theme(style="whitegrid", font_scale=1.1)
fig, ax = plt.subplots(figsize=(22, 10))

# Clip y-axis to focus on the interesting range (exclude extreme outliers)
y_max = df["val_mse_top20"].quantile(0.95) * 1.02
y_min = pareto["val_mse_top20"].min() - 0.015
ax.set_ylim(y_min, y_max)

# Discarded (gray)
ax.scatter(
    discarded["id"], discarded["val_mse_top20"],
    c="silver", s=60, alpha=0.6, zorder=2, label="Discarded", edgecolors="none",
)

# Kept (green)
ax.scatter(
    kept["id"], kept["val_mse_top20"],
    c="#2ca02c", s=80, alpha=0.9, zorder=3, label="Kept", edgecolors="white", linewidths=0.5,
)

# Running best step line
ax.step(
    pareto["id"], pareto["val_mse_top20"],
    where="post", color="#2ca02c", linewidth=2, alpha=0.7, zorder=2.5, label="Running best",
)

# Labels on Pareto points — placed directly like the reference image
for _, row in pareto.iterrows():
    ax.annotate(
        row["description"],
        xy=(row["id"], row["val_mse_top20"]),
        xytext=(6, -8), textcoords="offset points",
        fontsize=7.5, ha="left", va="top",
        color="#1a7a1a", alpha=0.85,
        rotation=30, rotation_mode="anchor",
    )

# Axes and title
n_total = len(df)
n_pareto = len(pareto)
ax.set_xlabel("Experiment #", fontsize=13)
ax.set_ylabel("Validation MSE top20 DE (lower is better)", fontsize=13)
ax.set_title(
    f"Autoresearch Progress: {n_total} Experiments, {n_pareto} Kept Improvements",
    fontsize=15, fontweight="bold",
)
ax.legend(loc="upper right", fontsize=11, framealpha=0.9)
sns.despine(ax=ax, left=False, bottom=True)

plt.tight_layout()

# --- Save ---
out = Path(__file__).parent
fig.savefig(out / "autoresearch_progress.png", dpi=150, bbox_inches="tight")
fig.savefig(out / "autoresearch_progress.pdf", bbox_inches="tight")
print(f"Saved: {out / 'autoresearch_progress.png'}")
print(f"Saved: {out / 'autoresearch_progress.pdf'}")
