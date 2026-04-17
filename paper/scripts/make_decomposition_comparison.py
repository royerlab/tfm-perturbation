"""PCA vs NMF/ICA decomposition comparison (Appendix figure)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import swiftascmaps  # noqa: F401 — registers swift.midnights cmap

# ── Config ────────────────────────────────────────────────────────────────────

TSV = (
    Path(__file__).resolve().parent.parent.parent
    / "autoresearch/multi_dataset_v4/multi_dataset_v4_results.tsv"
)
OUT_DIR = Path(__file__).resolve().parent.parent / "figures"

DATASETS = ["hepg2", "jurkat", "rpe1"]
DATASET_DISPLAY = {"hepg2": "HepG2", "jurkat": "Jurkat", "rpe1": "RPE1"}

_cm = plt.get_cmap("swift.midnights")
METHOD_COLORS = {
    "PCA": _cm(0.05),
    "ICA": _cm(0.45),
    "NMF + ICA": _cm(0.75),
}


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    df = pd.read_csv(TSV, sep="\t")

    # PCA baselines (topmod = top modalities with PCA decomposition)
    pca_base = (
        df[df["exp_type"] == "p1:baselines_topmod"]
        .set_index("dataset")["val_mse_top20"]
    )

    # NMF/ICA experiment rows
    nmfica_df = df[
        df["exp_type"].str.contains("nmf|ica", case=False, na=False)
    ].copy()

    # Categorise: ICA-only variants vs NMF+ICA
    ica_mask = nmfica_df["exp_type"].str.contains(
        "icaexp|icaseeds|icaparallel", na=False
    )
    nmf_mask = nmfica_df["exp_type"].str.contains("nmfica", na=False) & ~nmfica_df[
        "exp_type"
    ].str.contains("_ft", na=False)

    data: dict[str, dict[str, float]] = {}
    for ds in DATASETS:
        pca_val = float(pca_base.loc[ds])

        ds_ica = nmfica_df[ica_mask & (nmfica_df["dataset"] == ds)]
        best_ica = float(ds_ica["val_mse_top20"].min()) if len(ds_ica) > 0 else np.nan

        ds_nmf = nmfica_df[nmf_mask & (nmfica_df["dataset"] == ds)]
        best_nmf = float(ds_nmf["val_mse_top20"].min()) if len(ds_nmf) > 0 else np.nan

        data[ds] = {"PCA": pca_val, "ICA": best_ica, "NMF + ICA": best_nmf}

    # ── Plot ──────────────────────────────────────────────────────────────────
    methods = list(METHOD_COLORS)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.arange(len(DATASETS))
    width = 0.22

    for i, method in enumerate(methods):
        vals = [data[ds][method] if not np.isnan(data[ds].get(method, np.nan)) else 0
                for ds in DATASETS]
        bars = ax.bar(
            x + i * width,
            vals,
            width,
            label=method,
            color=METHOD_COLORS[method],
            edgecolor="#333333",
            linewidth=0.7,
            alpha=0.9,
        )

        # Annotate bars with value (PCA) or relative increase (others)
        for j, (bar, val) in enumerate(zip(bars, vals)):
            if val == 0:
                continue
            ds = DATASETS[j]
            pca_val = data[ds]["PCA"]
            if method == "PCA":
                label = f"{val:.2f}"
                y_offset = 0.12
            else:
                pct = (val - pca_val) / pca_val * 100
                label = f"+{pct:.0f}%"
                y_offset = 0.12
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + y_offset,
                label,
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
            )

    ax.set_xticks(x + width)
    ax.set_xticklabels([DATASET_DISPLAY[ds] for ds in DATASETS], fontsize=9)
    ax.set_ylabel(r"Validation relMSE (top-20 DE) $\downarrow$", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", labelsize=7)

    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    for fmt in ("pdf", "png"):
        path = OUT_DIR / f"decomposition_comparison.{fmt}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
