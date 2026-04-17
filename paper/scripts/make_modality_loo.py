"""Modality leave-one-out ablation figure (Appendix)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import swiftascmaps  # noqa: F401 — registers swift.midnights cmap

# ── Config ────────────────────────────────────────────────────────────────────

TSV = (
    Path(__file__).resolve().parent.parent.parent
    / "autoresearch/nadig_jurkat_v5/jurkat_v5_results.tsv"
)
OUT_DIR = Path(__file__).resolve().parent.parent / "figures"

# Map exp_type suffix → display name
MODALITY_NAMES = {
    "loo_no_esm": "ESM",
    "loo_no_biogpt": "BioGPT",
    "loo_no_funk": "Functional (CROP-seq)",
    "loo_no_strhigh": "Structure (high-res)",
    "loo_no_crispr": "CRISPR",
    "loo_no_strmed": "Structure (mid-res)",
}

_cm = plt.get_cmap("swift.midnights")


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    df = pd.read_csv(TSV, sep="\t")

    # 7-modality ridge baseline (best alpha)
    ridge_7mod = df[df["exp_type"] == "ridge_7mod"]
    baseline_mse = float(ridge_7mod["val_mse_top20"].min())
    print(f"7-mod ridge baseline val_mse: {baseline_mse:.4f}")

    # LOO rows — keep only those with explicit n_modalities=6 in key_params
    # and only modalities we want to show
    loo = df[
        df["exp_type"].isin(MODALITY_NAMES.keys())
        & df["key_params"].str.contains("n_modalities=6", na=False)
    ].copy()

    # Compute relative change
    loo["delta_pct"] = (loo["val_mse_top20"] - baseline_mse) / baseline_mse * 100
    loo["modality"] = loo["exp_type"].map(MODALITY_NAMES)

    # Sort by impact (largest increase = most important modality)
    loo = loo.sort_values("delta_pct", ascending=True)

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 3.2))

    y_pos = np.arange(len(loo))
    colors = [_cm(0.25) if d > 0 else _cm(0.65) for d in loo["delta_pct"]]

    bars = ax.barh(
        y_pos,
        loo["delta_pct"].values,
        color=colors,
        edgecolor="#333333",
        linewidth=0.7,
        alpha=0.9,
        height=0.6,
    )

    # Annotate bars
    for bar, delta in zip(bars, loo["delta_pct"].values):
        sign = "+" if delta >= 0 else ""
        ax.text(
            bar.get_width() + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{sign}{delta:.1f}%",
            va="center",
            ha="left",
            fontsize=7,
            fontweight="bold",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(loo["modality"].values, fontsize=8)
    ax.set_xlabel(
        r"$\Delta$ relMSE vs 6-modality baseline (%)", fontsize=9
    )
    ax.axvline(0, color="#555555", linewidth=0.8, zorder=0)
    ax.grid(axis="x", alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(labelsize=7)

    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    for fmt in ("pdf", "png"):
        path = OUT_DIR / f"modality_loo.{fmt}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
