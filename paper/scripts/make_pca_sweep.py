"""PCA dimension sweep figure (Appendix)."""

import re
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

_cm = plt.get_cmap("swift.midnights")


def _parse_pca_dim(key_params: str, prefix: str) -> int | None:
    """Extract PCA dimension from key_params string like 'y_pca=96'."""
    if pd.isna(key_params):
        return None
    m = re.search(rf"{prefix}=(\d+)", key_params)
    return int(m.group(1)) if m else None


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    df = pd.read_csv(TSV, sep="\t")

    # ── y_pca sweep (output PCA dimensions) ───────────────────────────────
    ypca = df[df["exp_type"] == "best3b_ypca"].copy()
    ypca["dim"] = ypca["key_params"].apply(lambda s: _parse_pca_dim(s, "y_pca"))
    ypca = ypca.dropna(subset=["dim"]).sort_values("dim")

    # ── x_pca sweep (input PCA dimensions) ────────────────────────────────
    xpca = df[df["exp_type"] == "best3b_xpca"].copy()
    xpca["dim"] = xpca["key_params"].apply(lambda s: _parse_pca_dim(s, "x_pca"))
    xpca = xpca.dropna(subset=["dim"]).sort_values("dim")

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)

    for ax, sweep_df, label, prefix in [
        (axes[0], ypca, "Output PCA components ($d_y$)", "y_pca"),
        (axes[1], xpca, "Input PCA components ($d_x$)", "x_pca"),
    ]:
        dims = sweep_df["dim"].values.astype(int)
        val_mse = sweep_df["val_mse_top20"].values
        test_mse = sweep_df["test_mse_top20"].values

        ax.plot(
            dims,
            val_mse,
            "o-",
            color=_cm(0.05),
            linewidth=2,
            markersize=6,
            label="Validation",
        )
        ax.plot(
            dims,
            test_mse,
            "s--",
            color=_cm(0.45),
            linewidth=2,
            markersize=5,
            label="Test",
        )

        # Mark optimum
        best_idx = np.argmin(val_mse)
        ax.axvline(
            dims[best_idx],
            color=_cm(0.05),
            linestyle=":",
            alpha=0.4,
            linewidth=1,
        )
        ax.annotate(
            f"$d={int(dims[best_idx])}$",
            xy=(dims[best_idx], val_mse[best_idx]),
            xytext=(8, -15),
            textcoords="offset points",
            fontsize=8,
            color=_cm(0.05),
            fontweight="bold",
        )

        ax.set_xlabel(label, fontsize=9)
        ax.set_xticks(dims)
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=8, frameon=False)

    axes[0].set_ylabel(r"relMSE (top-20 DE) $\downarrow$", fontsize=9)
    fig.suptitle("PCA dimension sweep (Jurkat, 3-modality TabICL)", fontsize=10,
                 fontweight="bold", y=1.02)

    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    for fmt in ("pdf", "png"):
        path = OUT_DIR / f"pca_sweep.{fmt}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
