"""Aggregate CD4 GW D1 DE-stats results (W&B project ``cd4gw_d1_destats``) and
write the paper table ``tables/cd4_gw_destats_results.tex``.

DE-stats targets are the published DESeq2 log fold changes rather than log1p
expression, with co-expression PCA features sourced from the D1 NTC
pseudobulk. Evaluated on donor D1 only with 5-fold perturbation-holdout CV.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BASE = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/cd4gw_d1_destats")
OUT = Path(__file__).resolve().parent.parent / "tables" / "cd4_gw_destats_results.tex"

MODELS = [
    ("Mean Baseline", ["mean_baseline_cd4_gw_d1"], "meanbaselinemodel", False),
    ("Bootstrap", ["bootstrap_error_cd4_gw_d1"], "bootstraperrormodel", True),
    ("CatBoost", ["catboost_topmod_cd4_gw_d1_perturbseq"],
     "catboost_multiview", False),
    ("PRESAGE", ["presage_cd4_gw_d1_topmod_perturbseq"], "presage", False),
    ("scGPT", ["scgpt_cd4_gw_d1"], "scgpt", False),
    ("scLAMBDA", ["sclambda_cd4_gw_d1"], "sclambda", False),
    ("TabICL", ["tabicl_multiview_cd4_gw_d1_perturbseq"],
     "tabicl_multiview", False),
    ("TabPFN", ["tabpfn_multiview_cd4_gw_d1_perturbseq"],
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


def load_metrics(configs: list[str], file_prefix: str | None) -> list[dict]:
    out: list[dict] = []
    for cfg in configs:
        for run_dir in sorted(BASE.glob(f"{cfg},*")):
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
    for label, configs, prefix, _ in MODELS:
        runs = load_metrics(configs, prefix)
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
    non_baseline = [m for m in MODELS if not m[3] and m[0] != "Mean Baseline"]
    rank_by_metric = {
        key: _ranks([res[name][key][0] for name, _, _, _ in non_baseline], direction)
        for key, _, direction in METRICS
    }

    header = (
        "\\begin{table}[t]\n"
        "\\caption{CD4 GW donor D1 with DESeq2 log fold-change targets. "
        "Models predict published DE statistics rather than log1p-normalised "
        "expression, and feature representations use co-expression PCA sourced "
        "from D1 NTC pseudobulks. Values are mean $\\pm$ std across 5 folds. "
        "Bootstrap resamples guide-level pseudobulks and is an oracle upper "
        "bound. Best learned model per column in \\textbf{bold}, second-best "
        "\\underline{underlined}. Superscript $^{(k/n)}$ denotes completed "
        "folds when fewer than all 5 folds finished within the wall time.}\n"
        "\\label{tab:cd4_gw_destats}\n"
        "\\centering\n"
        "\\footnotesize\n"
        "\\begin{tabular}{l" + "c" * len(METRICS) + "}\n"
        "\\toprule\n"
    )
    header += "Model & " + " & ".join(lbl for _, lbl, _ in METRICS) + " \\\\\n\\midrule\n"

    baseline_rows = []
    for name, _, _, _ in MODELS:
        if name not in ("Mean Baseline", "Bootstrap"):
            continue
        cells = [fmt(*res[name][k][:2], rank=0) for k, _, _ in METRICS]
        baseline_rows.append(f"{name} & " + " & ".join(cells) + " \\\\")

    ns = {name: res[name][METRICS[0][0]][2] for name, _, _, _ in MODELS}
    n_full = max(ns.values())

    learned_rows = []
    for name, _, _, _ in MODELS:
        if name in ("Mean Baseline", "Bootstrap"):
            continue
        cells = []
        for key, _, _ in METRICS:
            m, s, _ = res[name][key]
            rank = rank_by_metric[key].get(m, 0) if not np.isnan(m) else 0
            cells.append(fmt(m, s, rank))
        label = name + (f"$^{{({ns[name]}/{n_full})}}$" if ns[name] < n_full else "")
        learned_rows.append(f"{label} & " + " & ".join(cells) + " \\\\")

    body = "\n".join(baseline_rows) + "\n\\midrule\n" + "\n".join(learned_rows)
    footer = "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return header + body + footer


def main() -> None:
    res = collect()
    print("=== CD4 GW D1 DE-stats aggregate (mean ± std, n runs) ===")
    for name, _, _, _ in MODELS:
        line = [f"{name:>16}:"]
        for key, lbl, _ in METRICS:
            m, s, n = res[name][key]
            line.append(f"{lbl.split('$')[0].strip()}={m:.3f}±{s:.3f} (n={n})")
        print("  " + "  ".join(line))

    tex = build_table(res)
    OUT.write_text(tex)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
