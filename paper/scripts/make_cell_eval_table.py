"""Build LaTeX tables for the openproblems cell-level cell-eval results.

Reads ``openproblems_hvg2k/cell_eval/all_agg_results.csv``, aggregates
mean / SEM across (donor, cell_type) per model, and writes:

  - ``paper/tables/cell_eval_openproblems.tex`` — main table (7 models)
  - ``paper/tables/ot_vs_nn.tex`` — OT vs NN appendix comparison (rewritten)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent / "tables" / "raw"
PAPER_TABLES = Path(__file__).resolve().parent.parent / "tables"

MODEL_MAP = {
    "STACK-HVG2k": "STACK",
    "TabICL-HVG2k-pca100": "TabICL (OT)",
    "TabICL-HVG2k-pca100-NN": "TabICL (NN)",
    "CatBoost-HVG2k-pca100": "CatBoost (OT)",
    "CatBoost-HVG2k-pca100-NN": "CatBoost (NN)",
    "TabPFN-HVG2k-pca100": "TabPFN (OT)",
    "TabPFN-HVG2k-pca100-NN": "TabPFN (NN)",
}

MAIN_ORDER = [
    "TabICL (OT)",
    "CatBoost (OT)",
    "TabPFN (OT)",
    "STACK",
]

# OT-vs-NN appendix only includes TabICL and CatBoost: TabPFN-OT runs only
# completed for Donor~1, so a per-donor OT vs NN comparison is not available
# for it.
OT_NN_PAIRS = [
    ("TabICL (OT)", "TabICL (NN)"),
    ("CatBoost (OT)", "CatBoost (NN)"),
]

METRICS = [
    ("pearson_delta", r"Pearson $\Delta$$\uparrow$"),
    ("de_spearman_sig", r"DE Spearman$\uparrow$"),
    ("de_direction_match", r"Direction$\uparrow$"),
    ("de_sig_genes_recall", r"DE Recall$\uparrow$"),
    ("discrimination_score_cosine", r"Discrim.$\uparrow$"),
    ("pearson_edistance", r"Pearson E-dist.$\uparrow$"),
]


def load() -> pd.DataFrame:
    df = pd.read_csv(BASE / "cell_eval_openproblems_agg_raw.csv")
    df = df[df["statistic"] == "mean"].copy()
    df["model_label"] = df["model"].map(MODEL_MAP)
    missing = df[df["model_label"].isna()]["model"].unique()
    if len(missing):
        print(f"WARN: unmapped models skipped: {missing}")
    return df.dropna(subset=["model_label"]).reset_index(drop=True)


def _mean_sem(df: pd.DataFrame, model: str, metric: str) -> tuple[float, float, int]:
    vals = df.loc[df["model_label"] == model, metric].dropna().values
    if len(vals) == 0:
        return float("nan"), float("nan"), 0
    m = float(np.mean(vals))
    sem = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return m, sem, len(vals)


def _fmt(m: float, sem: float, rank: int) -> str:
    if np.isnan(m):
        return "---"
    core = rf"{m:.3f}\tiny{{$\pm${sem:.3f}}}"
    if rank == 1:
        return rf"\textbf{{{core}}}"
    if rank == 2:
        return rf"\underline{{{core}}}"
    return core


def _ranks(values: list[float]) -> dict[float, int]:
    """Rank unique values from best (1) down; NaN excluded."""
    sorted_vals = sorted({v for v in values if not np.isnan(v)}, reverse=True)
    return {v: i + 1 for i, v in enumerate(sorted_vals)}


def build_main_table(df: pd.DataFrame) -> str:
    # Restrict to Donor~1 so the per-cell sample size is balanced across the
    # four models (TabPFN-OT only completed for Donor~1; the other models'
    # full 3-donor results are reported per (donor, cell_type) in the OT-vs-NN
    # appendix and the source CSV).
    df = df[df["donor"] == "Donor_1"].copy()
    models = [m for m in MAIN_ORDER if m in df["model_label"].unique()]
    rows: list[tuple[str, dict[str, tuple[float, float, int]]]] = []
    for m in models:
        stats = {met: _mean_sem(df, m, met) for met, _ in METRICS}
        rows.append((m, stats))

    rank_by_metric = {
        met: _ranks([stats[met][0] for _, stats in rows]) for met, _ in METRICS
    }

    header = (
        "\\begin{table}[t]\n"
        "\\caption{Cell-level cross-cell-type prediction on the OpenProblems 2k HVG "
        "benchmark. Mean $\\pm$ SEM across 3 target cell types (NK, B, Myeloid) "
        "for Donor~1, with optimal-transport (OT) cell matching. "
        "Best per column in \\textbf{bold}, second-best \\underline{underlined}.}\n"
        "\\label{tab:cell_eval_openproblems}\n"
        "\\centering\n"
        "\\small\n"
        "\\begin{tabular}{l" + "c" * len(METRICS) + "}\n"
        "\\toprule\n"
    )
    header += "Model & " + " & ".join(lbl for _, lbl in METRICS) + " \\\\\n\\midrule\n"

    body_rows = []
    for m, stats in rows:
        cells = []
        for met, _ in METRICS:
            mm, sem, _ = stats[met]
            rank = rank_by_metric[met].get(mm, 0) if not np.isnan(mm) else 0
            cells.append(_fmt(mm, sem, rank))
        body_rows.append(f"{m} & " + " & ".join(cells) + " \\\\")

    footer = "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return header + "\n".join(body_rows) + footer


def build_ot_nn_table(df: pd.DataFrame) -> str:
    rows_text = []
    for ot_name, nn_name in OT_NN_PAIRS:
        for label in (ot_name, nn_name):
            if label not in df["model_label"].unique():
                continue
            cells = []
            for met, _ in METRICS:
                mm, _, _ = _mean_sem(df, label, met)
                pair_vals = [
                    _mean_sem(df, x, met)[0]
                    for x in (ot_name, nn_name)
                    if x in df["model_label"].unique()
                ]
                pair_vals = [v for v in pair_vals if not np.isnan(v)]
                is_best = (
                    len(pair_vals) > 0
                    and not np.isnan(mm)
                    and abs(mm - max(pair_vals)) < 1e-6
                )
                if np.isnan(mm):
                    cells.append("---")
                else:
                    core = f"{mm:.3f}"
                    cells.append(rf"\textbf{{{core}}}" if is_best else core)
            rows_text.append(f"{label} & " + " & ".join(cells) + " \\\\")
        rows_text.append("\\midrule")
    if rows_text and rows_text[-1] == "\\midrule":
        rows_text.pop()

    header = (
        "\\begin{table}[h]\n"
        "\\caption{Optimal-transport (OT) vs nearest-neighbour (NN) cell matching on the "
        "OpenProblems 2k HVG benchmark. Mean across 3 donors $\\times$ 3 target cell types. "
        "OT matching outperforms NN for both regressors (TabICL, CatBoost). "
        "TabPFN is omitted because the OT runs only completed for Donor~1.}\n"
        "\\label{tab:ot_vs_nn}\n"
        "\\centering\n"
        "\\small\n"
        "\\begin{tabular}{l" + "c" * len(METRICS) + "}\n"
        "\\toprule\n"
    )
    header += "Model & " + " & ".join(lbl for _, lbl in METRICS) + " \\\\\n\\midrule\n"
    footer = "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return header + "\n".join(rows_text) + footer


def main() -> None:
    df = load()
    print(f"Loaded {len(df)} rows. Models: {sorted(df['model_label'].unique())}")

    main_tex = build_main_table(df)
    out_main = PAPER_TABLES / "cell_eval_openproblems.tex"
    out_main.write_text(main_tex)
    print(f"Wrote {out_main}")

    ot_nn_tex = build_ot_nn_table(df)
    out_ot = PAPER_TABLES / "ot_vs_nn.tex"
    out_ot.write_text(ot_nn_tex)
    print(f"Wrote {out_ot}")


if __name__ == "__main__":
    main()
