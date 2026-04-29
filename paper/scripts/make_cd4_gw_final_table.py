"""Build CD4 GW within-donor results table (Table 2).

Reads only ``paper/tables/raw/cd4_gw_raw.csv`` so the table regenerates
purely from in-repo artefacts. To refresh the underlying CSV, rerun
``paper/scripts/dump_raw_results.py``.

Pools across (donor, fold) per model (2 donors x 5 folds = 10 runs).
Bootstrap is intentionally dropped from the pooled variant: with one row
per perturbation after pooling, the hierarchical resampler degenerates
to a deterministic oracle (cf. research_log_cd4_gw.md §4).
Writes a superscript annotation ``$^{(k/10)}$`` on the model label when
only ``k<10`` folds are available, so partial sweeps render cleanly.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

RAW_CSV = Path(__file__).resolve().parent.parent / "tables" / "raw" / "cd4_gw_raw.csv"
OUT = Path(__file__).resolve().parent.parent / "tables" / "cd4_gw_results.tex"

# Display label → (CSV "model" value, is_bootstrap)
MODELS = [
    ("Mean Baseline", "Mean Baseline", False),
    ("CatBoost",      "CatBoost",      False),
    ("PRESAGE",       "PRESAGE",       False),
    ("scGPT",         "scGPT",         False),
    ("scLAMBDA",      "scLAMBDA",      False),
    ("TabICL",        "TabICL",        False),
    ("TabPFN",        "TabPFN",        False),
]

METRICS = [
    ("paper_relative_mse_top20_de", r"Rel.~MSE$\downarrow$", "min"),
    ("paper_cosine_top20_de", r"Cosine$\uparrow$", "max"),
    ("paper_phenocopy_auroc", r"AUROC$\uparrow$", "max"),
    ("paper_phenocopy_recall_at_10", r"Recall@10$\uparrow$", "max"),
]


def collect() -> dict[str, dict[str, tuple[float, float, int]]]:
    """Group raw rows by `model` and aggregate (mean, std, n) per metric."""
    by_model: dict[str, list[dict]] = defaultdict(list)
    with open(RAW_CSV) as f:
        for r in csv.DictReader(f):
            by_model[r["model"]].append(r)
    res: dict[str, dict[str, tuple[float, float, int]]] = {}
    for label, csv_model, _ in MODELS:
        runs = by_model.get(csv_model, [])
        stats: dict[str, tuple[float, float, int]] = {}
        for key, _, _ in METRICS:
            vals: list[float] = []
            for r in runs:
                v = r.get(key)
                if v in (None, "", "nan"):
                    continue
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    continue
            if not vals:
                stats[key] = (float("nan"), float("nan"), 0)
            else:
                arr = np.asarray(vals, dtype=float)
                mean = float(arr.mean())
                std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                stats[key] = (mean, std, len(arr))
        res[label] = stats
    return res


def fmt(m: float, s: float, rank: int) -> str:
    if np.isnan(m):
        return "---"
    core = rf"{m:.3f}\tiny{{$\pm${s:.3f}}}"
    if rank == 1:
        return rf"\textbf{{{core}}}"
    if rank == 2:
        return rf"\underline{{{core}}}"
    return core


def _ranks(values: list[float], direction: str) -> dict[float, int]:
    uniq = sorted({v for v in values if not np.isnan(v)},
                  reverse=(direction == "max"))
    return {v: i + 1 for i, v in enumerate(uniq)}


def build_table(res: dict[str, dict[str, tuple[float, float, int]]]) -> str:
    n_target = 10  # 2 donors x 5 folds
    ns = {name: res[name][METRICS[0][0]][2] for name, _, _ in MODELS}

    # rankings computed only over learned models with complete coverage
    non_baseline = [m for m in MODELS if not m[2] and m[0] != "Mean Baseline"]
    rank_by_metric = {
        key: _ranks(
            [res[name][key][0] for name, _, _ in non_baseline
             if ns[name] == n_target],
            direction,
        )
        for key, _, direction in METRICS
    }

    header = (
        "\\begin{table}[t]\n"
        "\\caption{Within-donor prediction on the genome-wide CD4$^{+}$ T~cell "
        "Perturb-seq screen~\\citep{Zhu2025.12.23.696273}. Counts are pooled "
        "by perturbation before normalization; the gene panel is the union of "
        "the top-3{,}000 HVGs and the perturbations' on-target genes "
        "($\\approx 9$k genes per donor). Models are evaluated on two donors "
        "(D1, D2) with 5-fold perturbation-holdout cross-validation per donor. "
        "Values are mean $\\pm$ std across 2 donors $\\times$ 5 folds "
        "(10 runs per model). Tabular models (CatBoost, TabICL, TabPFN) use "
        "co-expression embedding enabled by default. Best learned model per "
        "column in \\textbf{bold}, second-best \\underline{underlined}. "
        "Superscript $^{(k/10)}$ denotes partial fold coverage.}\n"
        "\\label{tab:cd4_gw}\n"
        "\\centering\n"
        "\\footnotesize\n"
        "\\begin{tabular}{l" + "c" * len(METRICS) + "}\n"
        "\\toprule\n"
    )
    header += ("Model & "
               + " & ".join(lbl for _, lbl, _ in METRICS) + " \\\\\n\\midrule\n")

    def label_for(name: str) -> str:
        if ns[name] < n_target:
            return name + (rf"$^{{({ns[name]}/{n_target})}}$"
                           if ns[name] > 0 else r"$^{(0/10)}$")
        return name

    baseline_rows = []
    for name, _, _ in MODELS:
        if name != "Mean Baseline":
            continue
        cells = [fmt(*res[name][k][:2], rank=0) for k, _, _ in METRICS]
        baseline_rows.append(f"{label_for(name)} & " + " & ".join(cells) + " \\\\")

    learned_rows = []
    for name, _, _ in MODELS:
        if name == "Mean Baseline":
            continue
        cells = []
        for key, _, _ in METRICS:
            m, s, _ = res[name][key]
            rank = rank_by_metric[key].get(m, 0) if not np.isnan(m) else 0
            cells.append(fmt(m, s, rank))
        learned_rows.append(f"{label_for(name)} & " + " & ".join(cells) + " \\\\")

    body = "\n".join(baseline_rows) + "\n\\midrule\n" + "\n".join(learned_rows)
    footer = "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return header + body + footer


def main() -> None:
    res = collect()
    print("=== CD4 GW within-donor (cd4_gw_final_filter) aggregate ===")
    for name, _, _ in MODELS:
        line = [f"{name:>16}:"]
        for key, lbl, _ in METRICS:
            m, s, n = res[name][key]
            line.append(
                f"{lbl.split('$')[0].strip()}={m:.3f}\u00b1{s:.3f} (n={n})"
            )
        print("  " + "  ".join(line))

    tex = build_table(res)
    OUT.write_text(tex)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
