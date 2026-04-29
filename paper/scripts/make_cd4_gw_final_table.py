"""Aggregate CD4 GW within-donor results (W&B project ``cd4_gw_final_filter_pooled``)
and write the paper table ``tables/cd4_gw_results.tex``.

Reads test metrics from
``gexp_pred_results/cd4_gw_final_filter_pooled/{config},{hash}/logs/*_test_metrics.json``
for learned models, and from ``cd4_gw_final_filter/`` for the Bootstrap baseline
(unchanged across model-config iterations).
Pools across (donor, fold) per model (2 donors x 5 folds = 10 runs).
Co-expression embedding is enabled for the tabular models by default.

Writes a superscript annotation ``$^{(k/10)}$`` on the model label when only ``k<10``
folds are available, so partial sweeps render cleanly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BASE = Path(
    "/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/cd4_gw_final_filter_pooled"
)
# Bootstrap baseline lives in the older campaign dir (data-only, model-independent)
BOOTSTRAP_BASE = Path(
    "/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/cd4_gw_final_filter"
)
OUT = Path(__file__).resolve().parent.parent / "tables" / "cd4_gw_results.tex"

MODELS = [
    ("Mean Baseline",
     ["mean_baseline_cd4_gw_d1", "mean_baseline_cd4_gw_d2"],
     "meanbaselinemodel", False),
    # Bootstrap is intentionally dropped from the pooled variant: with one row
    # per perturbation after pooling, the hierarchical resampler degenerates
    # to a deterministic oracle (cf. research_log_cd4_gw.md §4).
    ("CatBoost",
     ["catboost_topmod_cd4_gw_d1_perturbseq",
      "catboost_topmod_cd4_gw_d2_perturbseq"],
     "catboost_multiview", False),
    ("PRESAGE",
     ["presage_cd4_gw_d1_perturbseq",
      "presage_cd4_gw_d2_perturbseq"],
     "presage", False),
    ("scGPT",
     ["scgpt_cd4_gw_d1", "scgpt_cd4_gw_d2"],
     "scgpt", False),
    ("scLAMBDA",
     ["sclambda_cd4_gw_d1", "sclambda_cd4_gw_d2"],
     "sclambda", False),
    ("TabICL",
     ["tabicl_multiview_cd4_gw_d1_perturbseq",
      "tabicl_multiview_cd4_gw_d2_perturbseq"],
     "tabicl_multiview", False),
    ("TabPFN",
     ["tabpfn_multiview_cd4_gw_d1_perturbseq",
      "tabpfn_multiview_cd4_gw_d2_perturbseq"],
     "tabicl_multiview", False),
]

METRICS = [
    ("paper_relative_mse_top20_de", r"Rel.~MSE$\downarrow$", "min"),
    ("paper_cosine_top20_de", r"Cosine$\uparrow$", "max"),
    ("paper_phenocopy_auroc", r"AUROC$\uparrow$", "max"),
    ("paper_phenocopy_recall_at_10", r"Recall@10$\uparrow$", "max"),
]


def _find_metrics_file(run_dir: Path, file_prefix: str | None) -> Path | None:
    logs = run_dir / "logs"
    if not logs.is_dir():
        return None
    if file_prefix is not None:
        candidate = logs / f"{file_prefix}_test_metrics.json"
        if candidate.exists():
            return candidate
    for p in logs.glob("*_test_metrics.json"):
        return p
    return None


def load_metrics(configs: list[str], file_prefix: str | None,
                 base: Path = BASE) -> list[dict]:
    out: list[dict] = []
    for cfg in configs:
        for run_dir in sorted(base.glob(f"{cfg},*")):
            metrics_file = _find_metrics_file(run_dir, file_prefix)
            if metrics_file is None:
                continue
            with metrics_file.open() as f:
                data = json.load(f)
            summary = data.get("summary", data)
            out.append(summary)
    return out


def collect() -> dict[str, dict[str, tuple[float, float, int]]]:
    res: dict[str, dict[str, tuple[float, float, int]]] = {}
    for label, configs, prefix, is_bootstrap in MODELS:
        base = BOOTSTRAP_BASE if is_bootstrap else BASE
        runs = load_metrics(configs, prefix, base=base)
        stats: dict[str, tuple[float, float, int]] = {}
        for key, _, _ in METRICS:
            vals = [r[key] for r in runs if key in r and r[key] is not None]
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
    ns = {name: res[name][METRICS[0][0]][2] for name, _, _, _ in MODELS}

    # rankings computed only over learned models with complete coverage
    non_baseline = [m for m in MODELS if not m[3] and m[0] != "Mean Baseline"]
    rank_by_metric = {
        key: _ranks(
            [res[name][key][0] for name, _, _, _ in non_baseline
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
    for name, _, _, _ in MODELS:
        if name != "Mean Baseline":
            continue
        cells = [fmt(*res[name][k][:2], rank=0) for k, _, _ in METRICS]
        baseline_rows.append(f"{label_for(name)} & " + " & ".join(cells) + " \\\\")

    learned_rows = []
    for name, _, _, _ in MODELS:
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
    for name, _, _, _ in MODELS:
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
