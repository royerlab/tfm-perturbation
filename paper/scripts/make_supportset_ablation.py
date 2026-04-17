"""Aggregate the support-set ablation (interp Q1) and write a paper figure + table.

Reads test metrics from
  - ``gexp_pred_results/tfm_supportset_random/{config},{hash}/logs/*_test_metrics.json``
  - ``gexp_pred_results/tfm_supportset_fps/{config},{hash}/logs/*_test_metrics.json``
  - ``gexp_pred_results/presage_final_perturbseq/{config},{hash}/logs/*_test_metrics.json``
    (100% baseline, reused)

Extracts per-run ``pct_train`` + ``train_selection`` from the resolved Hydra
config, then aggregates mean $\pm$ SEM across folds per (model, dataset, pct,
strategy) and writes:

  - ``paper/figures/supportset_ablation.{pdf,png}`` — 2 $\times$ 3 grid
    (2 models $\times$ 3 datasets), Pearson/relMSE-of-top-20 DE vs. pct_train
  - ``paper/tables/supportset_ablation.tex`` — aggregate table per model and dataset
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from _palette import MODEL_COLORS  # noqa: E402,F401
import swiftascmaps  # noqa: F401 — registers swift.* cmaps

BASE_ROOT = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results")
RANDOM_DIR = BASE_ROOT / "tfm_supportset_random"
FPS_DIR = BASE_ROOT / "tfm_supportset_fps"
BASELINE_DIR = BASE_ROOT / "presage_final_perturbseq"

CONFIGS = {
    "TabICL": {
        "HepG2": "tabicl_multiview_nadig_hepg2_perturbseq",
        "Jurkat": "tabicl_multiview_nadig_jurkat_perturbseq",
        "RPE1 Essential": "tabicl_multiview_replogle_rpe1_essential_unfiltered_perturbseq",
    },
    "TabPFN": {
        "HepG2": "tabpfn_multiview_nadig_hepg2_perturbseq",
        "Jurkat": "tabpfn_multiview_nadig_jurkat_perturbseq",
        "RPE1 Essential": "tabpfn_multiview_replogle_rpe1_essential_unfiltered_perturbseq",
    },
}

METRICS = [
    ("paper_relative_mse_top20_de", "Rel.~MSE (top-20 DE)", "min"),
    ("paper_cosine_top20_de", "Cosine (top-20 DE)", "max"),
    ("paper_phenocopy_auroc", "Phenocopy AUROC", "max"),
    ("paper_phenocopy_recall_at_10", "Phenocopy Recall@10", "max"),
]


def _metrics_file(run_dir: Path) -> Path | None:
    logs = run_dir / "logs"
    if not logs.is_dir():
        return None
    for p in logs.glob("*test_metrics.json"):
        return p
    return None


def _config_values(run_dir: Path) -> dict:
    cfg_path = run_dir / "wandb_hydra_config_resolved.yaml"
    if not cfg_path.exists():
        return {}
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    model = cfg.get("model", {}) or {}
    data = cfg.get("data", {}) or {}
    return {
        "pct_train": float(model.get("pct_train", 1.0)),
        "train_selection": str(model.get("train_selection", "random")),
        "split_id": int(data.get("split_id", -1)),
    }


def collect(config_dir: Path, strategy_override: str | None = None) -> list[dict]:
    rows: list[dict] = []
    for model, datasets in CONFIGS.items():
        for dataset, cfg_name in datasets.items():
            for run_dir in sorted(config_dir.glob(f"{cfg_name},*")):
                mf = _metrics_file(run_dir)
                if mf is None:
                    continue
                with mf.open() as f:
                    summary = json.load(f).get("summary", {})
                meta = _config_values(run_dir)
                strategy = strategy_override or meta.get(
                    "train_selection", "random"
                )
                row = {
                    "model": model,
                    "dataset": dataset,
                    "pct_train": meta.get("pct_train", 1.0),
                    "strategy": strategy,
                    "split_id": meta.get("split_id", -1),
                }
                for metric, _, _ in METRICS:
                    row[metric] = summary.get(metric, float("nan"))
                rows.append(row)
    return rows


def load_all() -> pd.DataFrame:
    rows: list[dict] = []
    rows.extend(collect(RANDOM_DIR, strategy_override="random"))
    rows.extend(collect(FPS_DIR, strategy_override="fps_effect"))

    baseline_rows = collect(BASELINE_DIR, strategy_override="baseline")
    for r in baseline_rows:
        r["pct_train"] = 1.0
    rows.extend(baseline_rows)

    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["model", "dataset", "pct_train", "strategy"])
    agg: list[dict] = []
    for (model, dataset, pct, strat), g in grouped:
        row = {
            "model": model,
            "dataset": dataset,
            "pct_train": pct,
            "strategy": strat,
            "n_runs": len(g),
        }
        for metric, _, _ in METRICS:
            vals = g[metric].dropna().values
            if len(vals) == 0:
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_sem"] = float("nan")
            else:
                row[f"{metric}_mean"] = float(np.mean(vals))
                row[f"{metric}_sem"] = (
                    float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                    if len(vals) > 1
                    else 0.0
                )
        agg.append(row)
    return pd.DataFrame(agg)


_midnights = plt.get_cmap("swift.midnights")
_red = plt.get_cmap("swift.red")

STRATEGY_PLOT = {
    "random": ("Random", _midnights(0.70), "o"),
    "fps_effect": ("FPS (diverse)", _midnights(0.25), "^"),
    "baseline": ("Full (100\\%)", _red(0.45), "s"),
}


def make_figure(agg: pd.DataFrame, out_dir: Path) -> None:
    datasets = ["HepG2", "Jurkat", "RPE1 Essential"]
    models = ["TabICL", "TabPFN"]
    metric_to_plot = METRICS[1]  # cosine_top20_de

    fig, axes = plt.subplots(
        len(models), len(datasets), figsize=(12, 6.5), sharex=True, sharey="row"
    )
    for i, model in enumerate(models):
        for j, dataset in enumerate(datasets):
            ax = axes[i, j]
            sub = agg[(agg["model"] == model) & (agg["dataset"] == dataset)]
            for strat in ["random", "fps_effect", "baseline"]:
                s = sub[sub["strategy"] == strat].sort_values("pct_train")
                if s.empty:
                    continue
                label, color, marker = STRATEGY_PLOT[strat]
                ax.errorbar(
                    s["pct_train"],
                    s[f"{metric_to_plot[0]}_mean"],
                    yerr=s[f"{metric_to_plot[0]}_sem"],
                    marker=marker, color=color, linewidth=2, markersize=7,
                    capsize=3, label=label, zorder=3,
                )
            ax.set_xticks([0.25, 0.5, 0.75, 1.0])
            ax.set_xticklabels(["25\\%", "50\\%", "75\\%", "100\\%"])
            ax.grid(alpha=0.3, linewidth=0.5)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            if i == 0:
                ax.set_title(dataset, fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{model}\n{metric_to_plot[1]}", fontsize=10)
            if i == len(models) - 1:
                ax.set_xlabel("Fraction of training perturbations", fontsize=10)
    axes[0, 0].legend(fontsize=9, loc="best", framealpha=0.9)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        p = out_dir / f"supportset_ablation.{fmt}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"Saved: {p}")
    plt.close(fig)


def make_table(agg: pd.DataFrame, out_path: Path) -> None:
    rows: list[str] = []
    for model in ["TabICL", "TabPFN"]:
        rows.append(f"\\midrule\n\\multicolumn{{5}}{{l}}{{\\textbf{{{model}}}}}\\\\")
        for dataset in ["HepG2", "Jurkat", "RPE1 Essential"]:
            sub = agg[(agg["model"] == model) & (agg["dataset"] == dataset)].copy()
            if sub.empty:
                continue
            sub_full = sub[sub["strategy"] == "baseline"]
            for pct in [0.25, 0.5, 0.75]:
                vals = []
                for strat in ["random", "fps_effect"]:
                    r = sub[(sub["strategy"] == strat) & (sub["pct_train"] == pct)]
                    if r.empty:
                        vals.append("---")
                    else:
                        m = r["paper_cosine_top20_de_mean"].values[0]
                        sem = r["paper_cosine_top20_de_sem"].values[0]
                        vals.append(f"{m:.3f}\\tiny{{$\\pm${sem:.3f}}}")
                rows.append(
                    f"{dataset} & {int(pct*100)}\\% & " + " & ".join(vals) + " & "
                    + (f"{sub_full['paper_cosine_top20_de_mean'].values[0]:.3f}"
                       if not sub_full.empty else "---")
                    + " \\\\"
                )

    header = (
        "\\begin{table}[h]\n"
        "\\caption{Support-set ablation for TabICL and TabPFN. Each row shows cosine "
        "similarity (top-20 DE) at a given fraction of training perturbations, "
        "comparing \\emph{random} subsampling (same seed across folds) with "
        "\\emph{farthest-point sampling (FPS)} on pseudobulk effect vectors. "
        "\\emph{Full} is the 100\\% baseline. Mean $\\pm$ SEM across 5 folds.}\n"
        "\\label{tab:supportset_ablation}\n"
        "\\centering\n"
        "\\small\n"
        "\\begin{tabular}{llccc}\n"
        "\\toprule\n"
        "Dataset & Frac. & Random & FPS & Full \\\\\n"
    )
    footer = "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + "\n".join(rows) + footer)
    print(f"Wrote: {out_path}")


def main() -> None:
    df = load_all()
    print(f"Loaded {len(df)} runs.")
    print(df.groupby(["model", "dataset", "strategy", "pct_train"]).size())

    agg = aggregate(df)
    csv_path = Path(__file__).resolve().parent / "supportset_ablation_agg.csv"
    agg.to_csv(csv_path, index=False)
    print(f"Wrote: {csv_path}")

    paper_root = Path(__file__).resolve().parent.parent
    make_figure(agg, paper_root / "figures")
    make_table(agg, paper_root / "tables" / "supportset_ablation.tex")


if __name__ == "__main__":
    main()
