"""Build the cross-experiment summary ranking table.

Aggregates main-text results from three experiments into a single
3x4 table whose cells are integer mean-rank-Borda ranks (1=best, 4=worst)
among the four target models {TabICL, TabPFN, CatBoost, domain-specific}:

  Row 1: Single-cell cross-cell-type (specialist: STACK)
  Row 2: Pseudobulk (cell-line Perturb-seq + CD4 GW pooled, specialist: PRESAGE)
  Row 3: Zebrafish zscape (specialist: Prophet)

Outputs:
  - paper/tables/table_summary.tex
  - paper/figures/table_summary.{pdf,png}
  - paper/tables/raw/table_summary_raw.csv
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "tables" / "raw"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"

TARGET_MODELS = ["TabICL", "TabPFN", "CatBoost", "Domain-specific"]
SPECIALIST_PER_EXP = {
    "Single-cell": "STACK",
    "Pseudobulk": "PRESAGE",
    "Zebrafish": "Prophet",
}
EXPERIMENTS = list(SPECIALIST_PER_EXP.keys())

# Single-cell raw model labels (cell_eval_openproblems_agg_raw.csv).
# Use OT variants only (matching cell_eval_openproblems.tex / main text).
SINGLE_CELL_MODEL_MAP = {
    "TabICL-HVG2k-pca100": "TabICL",
    "TabPFN-HVG2k-pca100": "TabPFN",
    "CatBoost-HVG2k-pca100": "CatBoost",
    "STACK-HVG2k": "STACK",
}

SINGLE_CELL_METRICS: list[tuple[str, bool]] = [
    ("pearson_delta", True),  # higher is better
    ("de_spearman_sig", True),
    ("de_direction_match", True),
    ("de_sig_genes_recall", True),
    ("discrimination_score_cosine", True),
    ("pearson_edistance", True),
]

PSEUDOBULK_METRICS: list[tuple[str, bool]] = [
    ("paper_relative_mse_top20_de", False),  # lower is better
    ("paper_cosine_top20_de", True),
    ("paper_phenocopy_auroc", True),
    ("paper_phenocopy_recall_at_10", True),
]

# Pseudobulk + CD4 GW share these raw model labels (no remapping needed).
PSEUDOBULK_KEEP = {"TabICL", "TabPFN", "CatBoost", "PRESAGE"}

ZSCAPE_METRICS: list[tuple[str, bool]] = [
    ("spearman", True),
    ("r2", True),
]

ZSCAPE_KEEP = {"TabICL", "TabPFN", "CatBoost", "Prophet"}


# ── Loaders ──────────────────────────────────────────────────────────────────


def load_single_cell() -> tuple[pd.DataFrame, list[tuple[str, bool]]]:
    """Long-format (model, condition_key, metric, value) for the single-cell row.

    Restricted to Donor_1 OT runs across all four models. TabPFN-OT only
    completed for Donor_1, so we restrict everyone to the same 3 cell types
    (NK, B, Myeloid) of Donor_1 to keep the per-cell rank set balanced.
    """
    df = pd.read_csv(RAW / "cell_eval_openproblems_agg_raw.csv")
    df = df[df["statistic"] == "mean"].copy()
    df = df[df["donor"] == "Donor_1"].copy()
    df["model"] = df["model"].map(SINGLE_CELL_MODEL_MAP)
    df = df.dropna(subset=["model"])
    df["condition_key"] = df["donor"].astype(str) + "::" + df["cell_type"].astype(str)
    metric_cols = [m for m, _ in SINGLE_CELL_METRICS]
    long = df.melt(
        id_vars=["model", "condition_key"],
        value_vars=metric_cols,
        var_name="metric",
        value_name="value",
    )
    return long, SINGLE_CELL_METRICS


def _load_pseudobulk_csv(path: Path, keys: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["model"].isin(PSEUDOBULK_KEEP)].copy()
    df["condition_key"] = path.stem + "::" + df[keys].astype(str).agg("__".join, axis=1)
    metric_cols = [m for m, _ in PSEUDOBULK_METRICS]
    long = df.melt(
        id_vars=["model", "condition_key"],
        value_vars=metric_cols,
        var_name="metric",
        value_name="value",
    )
    return long


def load_pseudobulk_pooled() -> tuple[pd.DataFrame, list[tuple[str, bool]]]:
    """Pool cell-line Perturb-seq and CD4 GW into a single long DataFrame."""
    cell_line = _load_pseudobulk_csv(
        RAW / "pseudobulk_perturbseq_raw.csv", keys=["dataset", "fold"]
    )
    cd4 = _load_pseudobulk_csv(RAW / "cd4_gw_raw.csv", keys=["donor", "fold"])
    long = pd.concat([cell_line, cd4], ignore_index=True)
    return long, PSEUDOBULK_METRICS


def load_zscape() -> tuple[pd.DataFrame, list[tuple[str, bool]]]:
    """Long-format zscape (5 folds x 2 metrics)."""
    df = pd.read_csv(RAW / "zscape_raw.csv")
    df = df[df["model"].isin(ZSCAPE_KEEP)].copy()
    keep_metrics = {m for m, _ in ZSCAPE_METRICS}
    df = df[df["metric"].isin(keep_metrics)].copy()
    df["condition_key"] = "fold" + df["fold"].astype(str)
    long = df.rename(columns={"mean": "value"})[
        ["model", "condition_key", "metric", "value"]
    ].copy()
    return long, ZSCAPE_METRICS


# ── Aggregation ──────────────────────────────────────────────────────────────


def aggregate_ranks(
    long: pd.DataFrame,
    metrics: list[tuple[str, bool]],
    models: list[str],
) -> pd.DataFrame:
    """Borda mean-rank aggregation.

    Parameters
    ----------
    long : pd.DataFrame
        Columns: model, condition_key, metric, value.
    metrics : list of (metric_name, higher_is_better)
        Direction map for ranking.
    models : list[str]
        Display names of the 4 models to include in the ranking universe.

    Returns
    -------
    pd.DataFrame indexed by model with columns:
        mean_rank, n_cells, final_rank.
    """
    long = long[long["model"].isin(models)].copy()

    # Wide: index=(condition_key, metric), columns=model, values=value.
    wide = long.pivot_table(
        index=["condition_key", "metric"],
        columns="model",
        values="value",
        aggfunc="first",
    )
    # Ensure all 4 models are columns even if entirely missing in this experiment.
    for m in models:
        if m not in wide.columns:
            wide[m] = np.nan
    wide = wide[models]

    # Per-cell ranks. Direction depends on the metric (level 1 of the index).
    rank_chunks = []
    for metric_name, higher_better in metrics:
        if metric_name not in wide.index.get_level_values("metric"):
            continue
        sub = wide.xs(metric_name, level="metric")
        # rank=1 = best; higher_better → ascending=False; lower_better → ascending=True.
        ranks = sub.rank(axis=1, method="average", ascending=not higher_better)
        rank_chunks.append(ranks)
    rank_df = pd.concat(rank_chunks, axis=0)

    summary = pd.DataFrame(
        {
            "mean_rank": rank_df.mean(axis=0, skipna=True),
            "n_cells": rank_df.notna().sum(axis=0),
        }
    )
    summary["final_rank"] = summary["mean_rank"].rank(method="min").astype(int)
    return summary.loc[models]


# ── LaTeX table ──────────────────────────────────────────────────────────────


def _fmt_rank(rank: int, is_best: bool, specialist: str | None = None) -> str:
    core = rf"\textbf{{{rank}}}" if is_best else f"{rank}"
    if specialist is not None:
        core = core + rf"\textsubscript{{{specialist}}}"
    return core


def build_table(rank_by_exp: dict[str, pd.DataFrame]) -> str:
    """Render the 3-row x 5-col LaTeX summary table."""
    header = (
        "\\begin{table}[t]\n"
        "\\caption{Cross-experiment summary of model rankings. Each cell is the "
        "integer mean-rank-Borda aggregate (1=best) computed by ranking the four "
        "column models within every (metric $\\times$ dataset $\\times$ fold) cell of "
        "the experiment and averaging. Domain-specific column shows the rank of "
        "the experiment's specialist (subscripted): STACK for single-cell "
        "cross-cell-type prediction, PRESAGE for the pooled pseudobulk row "
        "(cell-line Perturb-seq plus genome-wide CD4$^{+}$ T-cell screen), and "
        "Prophet for the zebrafish zscape developmental atlas. Best per row in "
        "\\textbf{bold}.}\n"
        "\\label{tab:summary_rankings}\n"
        "\\centering\n"
        "\\small\n"
        "\\begin{tabular}{lcccc}\n"
        "\\toprule\n"
        "Experiment & TabICL & TabPFN & CatBoost & Domain-specific \\\\\n"
        "\\midrule\n"
    )
    body_rows = []
    for exp in EXPERIMENTS:
        summary = rank_by_exp[exp]
        cells = []
        for model in TARGET_MODELS:
            display_model = (
                SPECIALIST_PER_EXP[exp] if model == "Domain-specific" else model
            )
            rank = int(summary.loc[display_model, "final_rank"])
            is_best = rank == 1
            specialist = SPECIALIST_PER_EXP[exp] if model == "Domain-specific" else None
            cells.append(_fmt_rank(rank, is_best, specialist))
        body_rows.append(f"{exp} & " + " & ".join(cells) + " \\\\")

    footer = "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return header + "\n".join(body_rows) + footer


# ── Figure ───────────────────────────────────────────────────────────────────


def build_figure(rank_by_exp: dict[str, pd.DataFrame]) -> plt.Figure:
    """Render a 3-row x 4-col heatmap of integer ranks."""
    n_rows, n_cols = len(EXPERIMENTS), len(TARGET_MODELS)
    rank_grid = np.zeros((n_rows, n_cols), dtype=int)
    cell_text = [["" for _ in range(n_cols)] for _ in range(n_rows)]

    for i, exp in enumerate(EXPERIMENTS):
        summary = rank_by_exp[exp]
        for j, model in enumerate(TARGET_MODELS):
            display_model = (
                SPECIALIST_PER_EXP[exp] if model == "Domain-specific" else model
            )
            rank = int(summary.loc[display_model, "final_rank"])
            rank_grid[i, j] = rank
            if model == "Domain-specific":
                cell_text[i][j] = f"{rank}\n({SPECIALIST_PER_EXP[exp]})"
            else:
                cell_text[i][j] = f"{rank}"

    cmap = LinearSegmentedColormap.from_list(
        "rank_rg",
        ["#2ca25f", "#a8ddb5", "#fdae61", "#d7191c"],
        N=4,
    )

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    im = ax.imshow(rank_grid, cmap=cmap, vmin=0.5, vmax=4.5, aspect="auto")

    for i in range(n_rows):
        for j in range(n_cols):
            rank = rank_grid[i, j]
            text_color = "white" if rank in (1, 4) else "#222222"
            fontweight = "bold" if rank == 1 else "normal"
            ax.text(
                j,
                i,
                cell_text[i][j],
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
                fontweight=fontweight,
            )

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(TARGET_MODELS, fontsize=10)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(EXPERIMENTS, fontsize=10)
    ax.tick_params(top=False, bottom=False, left=False, right=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, ticks=[1, 2, 3, 4], shrink=0.8, pad=0.03)
    cbar.set_label("Rank (1 = best)", fontsize=9)
    cbar.ax.tick_params(labelsize=9)

    ax.set_title(
        "Mean-rank Borda aggregation across all metrics, datasets, folds",
        fontsize=10,
        pad=10,
    )
    fig.tight_layout()
    return fig


# ── CSV dump ─────────────────────────────────────────────────────────────────


def build_csv(rank_by_exp: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for exp in EXPERIMENTS:
        summary = rank_by_exp[exp]
        for model in TARGET_MODELS:
            display_model = (
                SPECIALIST_PER_EXP[exp] if model == "Domain-specific" else model
            )
            row = summary.loc[display_model]
            rows.append(
                {
                    "experiment": exp,
                    "column": model,
                    "model": display_model,
                    "mean_rank": float(row["mean_rank"]),
                    "n_cells": int(row["n_cells"]),
                    "final_rank": int(row["final_rank"]),
                }
            )
    return pd.DataFrame(rows)


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    long_sc, metrics_sc = load_single_cell()
    long_pb, metrics_pb = load_pseudobulk_pooled()
    long_zs, metrics_zs = load_zscape()

    rank_by_exp = {
        "Single-cell": aggregate_ranks(
            long_sc,
            metrics_sc,
            ["TabICL", "TabPFN", "CatBoost", "STACK"],
        ),
        "Pseudobulk": aggregate_ranks(
            long_pb,
            metrics_pb,
            ["TabICL", "TabPFN", "CatBoost", "PRESAGE"],
        ),
        "Zebrafish": aggregate_ranks(
            long_zs,
            metrics_zs,
            ["TabICL", "TabPFN", "CatBoost", "Prophet"],
        ),
    }

    print("\nPer-experiment ranking summary:")
    for exp, summary in rank_by_exp.items():
        print(f"\n[{exp}]")
        print(summary.round(3).to_string())

    tex = build_table(rank_by_exp)
    out_tex = TABLES / "table_summary.tex"
    out_tex.write_text(tex)
    print(f"\nWrote {out_tex}")

    fig = build_figure(rank_by_exp)
    FIGURES.mkdir(exist_ok=True)
    for fmt in ("pdf", "png"):
        out_fig = FIGURES / f"table_summary.{fmt}"
        fig.savefig(out_fig, dpi=300, bbox_inches="tight")
        print(f"Wrote {out_fig}")
    plt.close(fig)

    csv_df = build_csv(rank_by_exp)
    out_csv = RAW / "table_summary_raw.csv"
    csv_df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
