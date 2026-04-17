"""Compile scGPT, scLAMBDA, PRESAGE, and mean_baseline results across all datasets."""

import json
from pathlib import Path

import pandas as pd

BASE = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results")

# Where each model's results live
SOURCES = {
    # (project_dir, model_prefix, metrics_filename_pattern)
    "scGPT": ("cross_modal_perturbation", "scgpt", "scgpt_test_metrics.json"),
    "scLAMBDA": ("cross_modal_perturbation", "sclambda", "sclambda_test_metrics.json"),
    "PRESAGE": ("presage_reproducible5", "presage", "presage_test_metrics.json"),
    "Mean baseline": (
        "mean-bootstrap-presage-perturbseq",
        "mean_baseline",
        "meanbaselinemodel_test_metrics.json",
    ),
    "Bootstrap error": (
        "mean-bootstrap-presage-perturbseq",
        "bootstrap_error",
        "bootstrap_error_test_metrics.json",
    ),
}

DATASETS = [
    "nadig_hepg2",
    "nadig_jurkat",
    "replogle_k562_essential_unfiltered",
    "replogle_k562_gw",
    "replogle_rpe1_essential_unfiltered",
]

METRICS = [
    "paper_relative_mse_top20_de",
    "paper_cosine_top20_de",
    "paper_phenocopy_auroc",
    "paper_phenocopy_recall_at_10",
]

METRIC_LABELS = {
    "paper_relative_mse_top20_de": "MSE (top20 DE)",
    "paper_cosine_top20_de": "Cosine (top20 DE)",
    "paper_phenocopy_auroc": "Phenocopy AUROC",
    "paper_phenocopy_recall_at_10": "Phenocopy R@10",
}


def collect_metrics(project_dir, model_prefix, metrics_filename, dataset):
    """Collect all fold metrics for a model-dataset pair."""
    pattern = f"{model_prefix}_{dataset},*"
    results_dir = BASE / project_dir
    values = []
    for d in sorted(results_dir.glob(pattern)):
        metrics_file = d / "logs" / metrics_filename
        if metrics_file.exists():
            with open(metrics_file) as f:
                m = json.load(f)
            values.append(m["summary"])
    return values


def main():
    rows = []
    for model_name, (project_dir, model_prefix, metrics_fn) in SOURCES.items():
        for dataset in DATASETS:
            folds = collect_metrics(project_dir, model_prefix, metrics_fn, dataset)
            if not folds:
                continue
            for metric in METRICS:
                vals = [f[metric] for f in folds if metric in f]
                if not vals:
                    continue
                mean = sum(vals) / len(vals)
                std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
                rows.append(
                    {
                        "Model": model_name,
                        "Dataset": dataset,
                        "Metric": METRIC_LABELS[metric],
                        "Mean": mean,
                        "Std": std,
                        "N_folds": len(vals),
                    }
                )

    df = pd.DataFrame(rows)

    # Print per-metric tables
    for metric_label in METRIC_LABELS.values():
        sub = df[df["Metric"] == metric_label].copy()
        if sub.empty:
            continue
        sub["value"] = sub.apply(
            lambda r: f"{r['Mean']:.4f} ± {r['Std']:.4f} (n={r['N_folds']})", axis=1
        )
        pivot = sub.pivot(index="Model", columns="Dataset", values="value")
        # Reorder
        model_order = [m for m in SOURCES if m in pivot.index]
        ds_order = [d for d in DATASETS if d in pivot.columns]
        pivot = pivot.loc[model_order, ds_order]
        print(f"\n{'='*100}")
        print(f"  {metric_label}")
        print(f"{'='*100}")
        print(pivot.to_string())
        print()

    # Save CSV
    out = Path(__file__).parent / "compiled_results.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved to {out}")

    # Also create a compact markdown table
    md_lines = ["# scGPT & scLAMBDA Benchmark Results\n"]
    for metric_label in METRIC_LABELS.values():
        sub = df[df["Metric"] == metric_label].copy()
        if sub.empty:
            continue
        sub["value"] = sub.apply(
            lambda r: f"{r['Mean']:.3f}±{r['Std']:.3f}", axis=1
        )
        pivot = sub.pivot(index="Model", columns="Dataset", values="value")
        model_order = [m for m in SOURCES if m in pivot.index]
        ds_order = [d for d in DATASETS if d in pivot.columns]
        pivot = pivot.loc[model_order, ds_order]

        # Shorten dataset names for markdown
        short = {
            "nadig_hepg2": "HepG2",
            "nadig_jurkat": "Jurkat",
            "replogle_k562_essential_unfiltered": "K562-ess",
            "replogle_k562_gw": "K562-GW",
            "replogle_rpe1_essential_unfiltered": "RPE1-ess",
        }
        pivot.columns = [short.get(c, c) for c in pivot.columns]

        md_lines.append(f"## {metric_label}\n")
        md_lines.append(pivot.to_markdown())
        md_lines.append("")

    md_path = Path(__file__).parent / "compiled_results.md"
    md_path.write_text("\n".join(md_lines))
    print(f"Saved markdown to {md_path}")


if __name__ == "__main__":
    main()
