"""Generate pseudobulk boxplot figures from wandb presage_final projects.

Produces:
  1. pseudobulk_boxplots.pdf — 4×5 grid (metrics × datasets), per-fold boxplots
  2. pseudobulk_boxplots_multimodal.pdf — same but from presage_final (multimodal)
  3. pseudobulk_summary.pdf — 1×4 summary (4 metrics), points = mean across folds per dataset

Usage:
    python paper/scripts/make_pseudobulk_boxplots_v2.py              # use cached JSON
    python paper/scripts/make_pseudobulk_boxplots_v2.py --refresh    # re-pull from wandb
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    import swiftascmaps  # noqa: F401
except ImportError:
    pass

# ── Config ────────────────────────────────────────────────────────────────────

CACHE_PATH = Path("/tmp/claude-6011/wandb_presage_final.json")

DATASETS = [
    "nadig_hepg2",
    "nadig_jurkat",
    "replogle_k562_essential_unfiltered",
    "replogle_k562_gw",
    "replogle_rpe1_essential_unfiltered",
]

DATASET_DISPLAY = {
    "nadig_hepg2": "Nadig HepG2",
    "nadig_jurkat": "Nadig Jurkat",
    "replogle_k562_essential_unfiltered": "Replogle K562\nEssential",
    "replogle_k562_gw": "Replogle K562\nGenome-Wide",
    "replogle_rpe1_essential_unfiltered": "Replogle RPE1\nEssential",
}

DATASET_SHORT = {
    "nadig_hepg2": "HepG2",
    "nadig_jurkat": "Jurkat",
    "replogle_k562_essential_unfiltered": "K562 Ess.",
    "replogle_k562_gw": "K562 GW",
    "replogle_rpe1_essential_unfiltered": "RPE1 Ess.",
}

METRICS = [
    ("paper_relative_mse_top20_de", "Rel. MSE (top-20 DE)", True),
    ("paper_cosine_top20_de", "Cosine Sim. (top-20 DE)", False),
    ("paper_phenocopy_auroc", "Phenocopy AUROC", False),
    ("paper_phenocopy_recall_at_10", "Phenocopy Recall@10", False),
]

# Dataset alias mapping for CatBoost short names
DATASET_ALIASES = {
    "k562_essential": "replogle_k562_essential_unfiltered",
    "k562_gw": "replogle_k562_gw",
    "rpe1_essential": "replogle_rpe1_essential_unfiltered",
}

# ── Prefix → (model_label, dataset) mapping ──────────────────────────────────

# presage_final: multi-modal models
MULTIMODAL_PREFIX_MAP = {
    "mean_baseline": "Mean",
    "bootstrap_error": "Bootstrap",
    "catboost_topmod": "CatBoost",
    "presage": "PRESAGE",
    "tabicl_multiview": "TabICL",
    "tabpfn_multiview": "TabPFN",
}

# presage_final_perturbseq: perturb-seq-only models
PERTURBSEQ_PREFIX_MAP = {
    "catboost_topmod": "CatBoost",
    "presage": "PRESAGE",
    "tabicl_multiview": "TabICL",
    "tabpfn_multiview": "TabPFN",
    "scgpt": "scGPT",
    "sclambda": "scLAMBDA",
}

# ── Model display order and colors ───────────────────────────────────────────

PERTURBSEQ_ORDER = [
    "Mean",
    "Bootstrap",
    "CatBoost",
    "scLAMBDA",
    "scGPT",
    "PRESAGE",
    "TabPFN",
    "TabICL",
]

MULTIMODAL_ORDER = [
    "Mean",
    "Bootstrap",
    "CatBoost",
    "PRESAGE",
    "TabPFN",
    "TabICL",
]

_cm = plt.get_cmap("swift.midnights") if "swift.midnights" in plt.colormaps() else plt.get_cmap("viridis")

MODEL_COLORS = {
    "Mean": _cm(0.97),
    "Bootstrap": _cm(0.82),
    "CatBoost": _cm(0.65),
    "scLAMBDA": _cm(0.55),
    "scGPT": _cm(0.45),
    "PRESAGE": _cm(0.35),
    "TabPFN": _cm(0.15),
    "TabICL": _cm(0.05),
}


# ── Data loading ──────────────────────────────────────────────────────────────


def _parse_prefix(run_prefix, prefix_map):
    """Parse a wandb run prefix into (model_label, dataset)."""
    for model_prefix, model_label in sorted(prefix_map.items(), key=lambda x: -len(x[0])):
        if run_prefix.startswith(model_prefix + "_"):
            dataset_part = run_prefix[len(model_prefix) + 1 :]
            # Strip _perturbseq suffix
            if dataset_part.endswith("_perturbseq"):
                dataset_part = dataset_part[: -len("_perturbseq")]
            dataset_part = DATASET_ALIASES.get(dataset_part, dataset_part)
            if dataset_part in DATASETS:
                return model_label, dataset_part
    return None, None


def pull_from_wandb():
    """Pull fresh data from wandb and cache to JSON."""
    import wandb

    api = wandb.Api()
    metric_keys = [f"test/{m[0]}" for m in METRICS]

    def _pull(project):
        runs = api.runs(f"gpalla/{project}", per_page=1000)
        groups = defaultdict(list)
        for r in runs:
            if r.state != "finished":
                continue
            prefix = r.name.split(",")[0]
            rec = {}
            for m in metric_keys:
                val = r.summary.get(m)
                if val is not None:
                    rec[m.replace("test/", "")] = val
            if rec:
                groups[prefix].append(rec)
        return dict(groups)

    data = {
        "presage_final": _pull("presage_final"),
        "presage_final_perturbseq": _pull("presage_final_perturbseq"),
    }
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Cached to {CACHE_PATH}")
    return data


def load_data(project_key, prefix_map):
    """Load data from cache, returns {model: {dataset: {metric: [vals]}}}."""
    with open(CACHE_PATH) as f:
        raw = json.load(f)

    project_data = raw[project_key]
    result = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for run_prefix, fold_list in project_data.items():
        model_label, dataset = _parse_prefix(run_prefix, prefix_map)
        if model_label is None:
            continue
        for fold_rec in fold_list:
            for metric_key, _, _ in METRICS:
                val = fold_rec.get(metric_key)
                if val is not None:
                    result[model_label][dataset][metric_key].append(val)

    return result


def load_perturbseq_data():
    """Load perturb-seq-only data (from both projects for baselines)."""
    # Baselines (mean, bootstrap) from presage_final
    baselines = load_data("presage_final", {"mean_baseline": "Mean", "bootstrap_error": "Bootstrap"})
    # Learned models from presage_final_perturbseq
    learned = load_data("presage_final_perturbseq", PERTURBSEQ_PREFIX_MAP)
    # Merge
    for model, ds_dict in baselines.items():
        for ds, met_dict in ds_dict.items():
            for met, vals in met_dict.items():
                learned[model][ds][met] = vals
    return learned


def load_multimodal_data():
    """Load multi-modal data from presage_final."""
    return load_data("presage_final", MULTIMODAL_PREFIX_MAP)


# ── Plotting (4×5 grid) ──────────────────────────────────────────────────────


def make_grid_figure(all_data, model_order):
    """Create 4×5 boxplot grid (metrics × datasets)."""
    n_metrics = len(METRICS)
    n_datasets = len(DATASETS)

    fig, axes = plt.subplots(
        n_metrics,
        n_datasets,
        figsize=(n_datasets * 3.4, n_metrics * 2.6),
        sharey="row",
    )

    for row, (metric_key, metric_name, lower_better) in enumerate(METRICS):
        for col, ds in enumerate(DATASETS):
            ax = axes[row, col]
            positions, data_for_box, colors = [], [], []
            pos = 0
            for model in model_order:
                vals = all_data.get(model, {}).get(ds, {}).get(metric_key, [])
                data_for_box.append(vals if vals else [np.nan])
                colors.append(MODEL_COLORS.get(model, "#999999"))
                positions.append(pos)
                pos += 1
                if model == "Bootstrap":
                    pos += 0.5

            bp = ax.boxplot(
                data_for_box,
                positions=positions,
                widths=0.6,
                patch_artist=True,
                showfliers=True,
                flierprops=dict(marker="o", markersize=3, alpha=0.5),
                medianprops=dict(color="white", linewidth=1.5),
                whiskerprops=dict(color="#555555", linewidth=0.8),
                capprops=dict(color="#555555", linewidth=0.8),
            )
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_edgecolor("#333333")
                patch.set_linewidth(0.7)
                patch.set_alpha(0.9)

            rng = np.random.default_rng(42)
            for p, vals, color in zip(positions, data_for_box, colors):
                clean = [v for v in vals if not np.isnan(v)]
                if clean:
                    jitter = rng.uniform(-0.12, 0.12, size=len(clean))
                    ax.scatter(
                        p + jitter, clean, s=12, color="white",
                        edgecolors="#333333", linewidths=0.5, zorder=5, alpha=0.8,
                    )

            ax.set_xticks(positions)
            if row == n_metrics - 1:
                labels = [m.replace("Mean", "Mean").replace(" Baseline", "") for m in model_order]
                ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
            else:
                ax.set_xticklabels([])

            if row == 0:
                ax.set_title(DATASET_DISPLAY[ds], fontsize=9, fontweight="bold")
            if col == 0:
                short = {
                    "paper_relative_mse_top20_de": "Rel. MSE\n(top-20 DE)",
                    "paper_cosine_top20_de": "Cosine Sim.\n(top-20 DE)",
                    "paper_phenocopy_auroc": "Phenocopy\nAUROC",
                    "paper_phenocopy_recall_at_10": "Phenocopy\nRecall@10",
                }
                arrow = r" $\downarrow$" if lower_better else r" $\uparrow$"
                ax.set_ylabel(short[metric_key] + arrow, fontsize=8)

            ax.grid(axis="y", alpha=0.3, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", labelsize=7)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)

    fig.tight_layout(h_pad=1.0, w_pad=0.5)
    return fig


# ── Summary figure (1×4, mean across folds per dataset) ──────────────────────


def make_summary_figure(all_data, model_order):
    """Create 1×4 boxplot: each point = mean across folds for one dataset."""
    n_metrics = len(METRICS)
    fig, axes = plt.subplots(1, n_metrics, figsize=(n_metrics * 3.5, 3.5))

    for col, (metric_key, metric_name, lower_better) in enumerate(METRICS):
        ax = axes[col]
        positions, data_for_box, colors = [], [], []
        pos = 0
        for model in model_order:
            # For each dataset, compute mean across folds → one point per dataset
            ds_means = []
            for ds in DATASETS:
                vals = all_data.get(model, {}).get(ds, {}).get(metric_key, [])
                if vals:
                    ds_means.append(np.mean(vals))
            data_for_box.append(ds_means if ds_means else [np.nan])
            colors.append(MODEL_COLORS.get(model, "#999999"))
            positions.append(pos)
            pos += 1
            if model == "Bootstrap":
                pos += 0.5

        bp = ax.boxplot(
            data_for_box,
            positions=positions,
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="white", linewidth=1.5),
            whiskerprops=dict(color="#555555", linewidth=0.8),
            capprops=dict(color="#555555", linewidth=0.8),
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_edgecolor("#333333")
            patch.set_linewidth(0.7)
            patch.set_alpha(0.9)

        # Overlay individual dataset points with labels
        rng = np.random.default_rng(42)
        for p, vals, color in zip(positions, data_for_box, colors):
            clean = [v for v in vals if not np.isnan(v)]
            if clean:
                jitter = rng.uniform(-0.1, 0.1, size=len(clean))
                ax.scatter(
                    p + jitter, clean, s=20, color="white",
                    edgecolors="#333333", linewidths=0.6, zorder=5, alpha=0.9,
                )

        ax.set_xticks(positions)
        labels = [m.replace("Mean", "Mean").replace(" Baseline", "") for m in model_order]
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)

        short = {
            "paper_relative_mse_top20_de": "Rel. MSE (top-20 DE)",
            "paper_cosine_top20_de": "Cosine Sim. (top-20 DE)",
            "paper_phenocopy_auroc": "Phenocopy AUROC",
            "paper_phenocopy_recall_at_10": "Phenocopy Recall@10",
        }
        arrow = r" $\downarrow$" if lower_better else r" $\uparrow$"
        ax.set_title(short[metric_key] + arrow, fontsize=9, fontweight="bold")
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=7)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    fig.tight_layout(w_pad=1.0)
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if "--refresh" in sys.argv or not CACHE_PATH.exists():
        print("Pulling from wandb...")
        pull_from_wandb()

    out_dir = Path(__file__).resolve().parent.parent / "figures"
    out_dir.mkdir(exist_ok=True)

    # 1. Perturb-seq-only boxplots
    print("Loading perturb-seq data...")
    ps_data = load_perturbseq_data()
    for m in PERTURBSEQ_ORDER:
        for ds in DATASETS:
            n = len(ps_data.get(m, {}).get(ds, {}).get(METRICS[0][0], []))
            if n != 5:
                print(f"  WARNING: {m}/{ds}: {n} folds")

    print("Creating perturb-seq boxplots...")
    fig1 = make_grid_figure(ps_data, PERTURBSEQ_ORDER)
    for fmt in ("pdf", "png"):
        fig1.savefig(out_dir / f"pseudobulk_boxplots.{fmt}", dpi=300, bbox_inches="tight")
    print(f"  Saved: {out_dir / 'pseudobulk_boxplots.pdf'}")
    plt.close(fig1)

    # 2. Multi-modal boxplots
    print("Loading multi-modal data...")
    mm_data = load_multimodal_data()
    print("Creating multi-modal boxplots...")
    fig2 = make_grid_figure(mm_data, MULTIMODAL_ORDER)
    for fmt in ("pdf", "png"):
        fig2.savefig(out_dir / f"pseudobulk_boxplots_multimodal.{fmt}", dpi=300, bbox_inches="tight")
    print(f"  Saved: {out_dir / 'pseudobulk_boxplots_multimodal.pdf'}")
    plt.close(fig2)

    # 3. Summary figure (perturb-seq, 1×4)
    print("Creating summary figure...")
    fig3 = make_summary_figure(ps_data, PERTURBSEQ_ORDER)
    for fmt in ("pdf", "png"):
        fig3.savefig(out_dir / f"pseudobulk_summary.{fmt}", dpi=300, bbox_inches="tight")
    print(f"  Saved: {out_dir / 'pseudobulk_summary.pdf'}")
    plt.close(fig3)

    print("Done!")
