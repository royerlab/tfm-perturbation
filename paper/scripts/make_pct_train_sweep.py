"""Regenerate pct_train sweep figure with swift.midnights palette."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _palette import MODEL_COLORS, MODEL_MARKERS  # noqa: E402

MODEL_ORDER = ["TabICL", "TabPFN", "PRESAGE", "CatBoost"]
COLORS = {m: MODEL_COLORS[m] for m in MODEL_ORDER}
MARKERS = {m: MODEL_MARKERS[m] for m in MODEL_ORDER}

RESULTS_BASE = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results")

# ── Sources ──────────────────────────────────────────────────────────────────

# pct_train < 1.0 come from the sweep directory (pct_train_sweep/).
# pct_train = 1.0 anchors come from presage_final/ for all four models —
# the non-perturbseq (multi-modal) variants — so each model's curve is
# internally consistent with its own pct<1.0 sweep.
# TabPFN's logger writes "tabicl_multiview_test_metrics.json" (inherited name).
FULL_SOURCES = {
    "TabICL": {
        "dir": RESULTS_BASE / "presage_final",
        "prefix": "tabicl_multiview_",
        "json": "tabicl_multiview_test_metrics.json",
    },
    "TabPFN": {
        "dir": RESULTS_BASE / "presage_final",
        "prefix": "tabpfn_multiview_",
        "json": "tabicl_multiview_test_metrics.json",
    },
    "PRESAGE": {
        "dir": RESULTS_BASE / "presage_final",
        "prefix": "presage_",
        "json": "presage_test_metrics.json",
    },
    "CatBoost": {
        "dir": RESULTS_BASE / "presage_final",
        "prefix": "catboost_topmod_",
        "json": "catboost_multiview_test_metrics.json",
    },
}

SWEEP_DIR = RESULTS_BASE / "pct_train_sweep"

SWEEP_JSON_MAP = {
    "tabicl_multiview": ("TabICL", "tabicl_multiview_test_metrics.json"),
    "tabpfn_multiview": ("TabPFN", "tabicl_multiview_test_metrics.json"),
    "presage": ("PRESAGE", "presage_test_metrics.json"),
    # New (current) catboost configs use "catboost_topmod_" prefix.
    # Old runs used "catboost_multiview_" — kept for legacy compatibility.
    "catboost_topmod": ("CatBoost", "catboost_multiview_test_metrics.json"),
    "catboost_multiview": ("CatBoost", "catboost_multiview_test_metrics.json"),
}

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
    "replogle_k562_gw": "Replogle K562 GW",
    "replogle_rpe1_essential_unfiltered": "Replogle RPE1\nEssential",
}

DATASET_ALIASES = {
    "k562_essential": "replogle_k562_essential_unfiltered",
    "k562_gw": "replogle_k562_gw",
    "rpe1_essential": "replogle_rpe1_essential_unfiltered",
}

METRICS = [
    ("paper_relative_mse_top20_de", "Rel. MSE (top-20 DE)", True),
    ("paper_cosine_top20_de", "Cosine Sim. (top-20 DE)", False),
    ("paper_phenocopy_auroc", "Phenocopy AUROC", False),
    ("paper_phenocopy_recall_at_10", "Phenocopy Recall@10", False),
]

FRACTIONS = [0.25, 0.5, 0.75, 1.0]


# ── Data loading ─────────────────────────────────────────────────────────────

def _norm_dataset(name: str) -> str:
    """Normalize dataset name, stripping suffixes and applying aliases."""
    if name.endswith("_perturbseq"):
        name = name[:-len("_perturbseq")]
    return DATASET_ALIASES.get(name, name)


def load_sweep_data() -> dict:
    """Load pct_train < 1.0 from sweep directory.

    Returns {model: {dataset: {fraction: {metric: [values]}}}}
    """
    data: dict = {m: {d: {} for d in DATASETS} for m in MODEL_ORDER}

    for run_dir in sorted(SWEEP_DIR.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith("2026"):
            continue

        # Read hydra config for pct_train and dataset
        cfg_path = run_dir / "wandb_hydra_config_resolved.yaml"
        if not cfg_path.exists():
            continue
        pct_train = None
        dataset_raw = None
        with open(cfg_path) as f:
            for line in f:
                if "pct_train:" in line and "seed" not in line:
                    pct_train = float(line.split(":")[1].strip())
                if "dataset:" in line:
                    dataset_raw = line.split(":")[1].strip()
        if pct_train is None or pct_train >= 1.0 or dataset_raw is None:
            continue
        dataset = _norm_dataset(dataset_raw)
        if dataset not in DATASETS:
            continue

        # Identify model from run name
        run_name = run_dir.name.split(",")[0]
        model = None
        json_name = None
        for prefix, (m, jn) in SWEEP_JSON_MAP.items():
            if run_name.startswith(prefix):
                model = m
                json_name = jn
                break
        if model is None:
            continue

        # Read metrics
        json_path = run_dir / "logs" / json_name
        if not json_path.exists():
            continue
        with open(json_path) as f:
            summary = json.load(f).get("summary", {})

        frac = round(pct_train, 2)
        if frac not in data[model][dataset]:
            data[model][dataset][frac] = {m: [] for m, _, _ in METRICS}
        for mk, _, _ in METRICS:
            if mk in summary:
                data[model][dataset][frac][mk].append(summary[mk])

    return data


def load_full_data(data: dict) -> dict:
    """Add pct_train=1.0 from best-recipe directories."""
    for model, src in FULL_SOURCES.items():
        for run_dir in sorted(src["dir"].iterdir()):
            if not run_dir.is_dir() or not run_dir.name.startswith(src["prefix"]):
                continue
            ds_part = run_dir.name.split(",")[0].replace(src["prefix"], "")
            dataset = _norm_dataset(ds_part)
            if dataset not in DATASETS:
                continue
            json_path = run_dir / "logs" / src["json"]
            if not json_path.exists():
                continue
            with open(json_path) as f:
                summary = json.load(f).get("summary", {})
            if 1.0 not in data[model][dataset]:
                data[model][dataset][1.0] = {m: [] for m, _, _ in METRICS}
            for mk, _, _ in METRICS:
                if mk in summary:
                    data[model][dataset][1.0][mk].append(summary[mk])
    return data


# ── Plot ─────────────────────────────────────────────────────────────────────

def make_figure(data: dict) -> plt.Figure:
    n_metrics = len(METRICS)
    n_datasets = len(DATASETS)

    fig, axes = plt.subplots(
        n_metrics, n_datasets,
        figsize=(n_datasets * 3.4, n_metrics * 2.8),
        sharey="row",
    )

    for row, (mk, label, lower_better) in enumerate(METRICS):
        for col, ds in enumerate(DATASETS):
            ax = axes[row, col]
            for model in MODEL_ORDER:
                fracs = []
                means = []
                stds = []
                for frac in FRACTIONS:
                    vals = data[model][ds].get(frac, {}).get(mk, [])
                    if vals:
                        fracs.append(frac)
                        means.append(np.mean(vals))
                        stds.append(np.std(vals))
                if fracs:
                    m_arr = np.array(means)
                    s_arr = np.array(stds)
                    ax.plot(
                        fracs, m_arr,
                        marker=MARKERS[model], color=COLORS[model],
                        linewidth=2, markersize=5, label=model, zorder=3,
                    )
                    ax.fill_between(
                        fracs, m_arr - s_arr, m_arr + s_arr,
                        alpha=0.15, color=COLORS[model],
                    )

            ax.set_xticks(FRACTIONS)
            if row == n_metrics - 1:
                ax.set_xticklabels(["25%", "50%", "75%", "100%"], fontsize=8)
                ax.set_xlabel("Training data", fontsize=9)
            else:
                ax.set_xticklabels([])

            if row == 0:
                ax.set_title(DATASET_DISPLAY[ds], fontsize=9, fontweight="bold")

            if col == 0:
                arrow = r" $\downarrow$" if lower_better else r" $\uparrow$"
                ax.set_ylabel(label + arrow, fontsize=9)

            ax.grid(axis="y", alpha=0.3, linewidth=0.5)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            ax.tick_params(axis="y", labelsize=7)

    # Single legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center",
        ncol=len(MODEL_ORDER), fontsize=9, frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


if __name__ == "__main__":
    print("Loading sweep data (pct_train < 1.0)...")
    data = load_sweep_data()
    print("Loading full data (pct_train = 1.0)...")
    data = load_full_data(data)

    # Summary
    for model in MODEL_ORDER:
        for ds in DATASETS:
            fracs_found = sorted(data[model][ds].keys())
            n = {f: len(data[model][ds][f].get("paper_relative_mse_top20_de", []))
                 for f in fracs_found}
            if any(v == 0 for v in n.values()):
                print(f"  WARNING: {model}/{ds}: {n}")

    print("Creating figure...")
    fig = make_figure(data)
    out = Path(__file__).resolve().parent.parent / "figures"
    for fmt in ("pdf", "png"):
        p = out / f"pct_train_sweep.{fmt}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"Saved: {p}")
    plt.close(fig)
