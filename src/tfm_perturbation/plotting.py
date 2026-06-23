"""Shared plotting constants and theme for benchmark visualizations."""

from __future__ import annotations

# Canonical display labels for model classes (raw class name → display label)
MODEL_DISPLAY: dict[str, str] = {
    "MeanBaselineModel": "Mean Baseline",
    "MeanBaseline": "Mean Baseline",
    "BootstrapErrorModel": "Bootstrap",
    "BootstrapError": "Bootstrap",
    "CatBoostMultiviewModel": "CatBoost",
    "CatBoostMultiview": "CatBoost",
    "PRESAGEModel": "PRESAGE",
    "PRESAGE": "PRESAGE",
    "ScGPTModel": "scGPT",
    "ScGPT": "scGPT",
    "ScLAMBDAModel": "scLAMBDA",
    "ScLAMBDA": "scLAMBDA",
    "TabICLMultiviewModel": "TabICL",
    "TabICLMultiview": "TabICL",
    "TabPFNMultiviewModel": "TabPFN",
    "TabPFNMultiview": "TabPFN",
}

# Preferred display ordering (baselines first, then learned models)
MODEL_ORDER: list[str] = [
    "Mean Baseline",
    "Bootstrap",
    "CatBoost",
    "PRESAGE",
    "scGPT",
    "scLAMBDA",
    "TabPFN",
    "TabICL",
]

# Curated color palette — grays for baselines, distinct hues for learned models
MODEL_PALETTE: dict[str, str] = {
    "Mean Baseline": "#bdbdbd",
    "Bootstrap": "#737373",
    "CatBoost": "#66c2a5",
    "PRESAGE": "#fc8d62",
    "scGPT": "#e78ac3",
    "scLAMBDA": "#a6d854",
    "TabPFN": "#b3c4e6",  # lighter shade of TabICL blue
    "TabICL": "#8da0cb",
}

# Raw metric key → (display_name, direction)
METRIC_DISPLAY: dict[str, tuple[str, str]] = {
    "test/paper_relative_mse_top20_de": ("Relative MSE (top-20 DE)", "lower"),
    "test/paper_phenocopy_auroc": ("Phenocopy AUROC", "higher"),
    "test/paper_phenocopy_recall_at_10": ("Phenocopy Recall@10", "higher"),
    "test/paper_cosine_top20_de": ("Cosine Similarity (top-20 DE)", "higher"),
}

# Raw dataset key → human-readable name
DATASET_DISPLAY: dict[str, str] = {
    "nadig_hepg2": "Nadig HepG2",
    "nadig_jurkat": "Nadig Jurkat",
    "replogle_k562_essential_unfiltered": "Replogle K562 Essential",
    "replogle_k562_gw": "Replogle K562 GW",
    "replogle_rpe1_essential_unfiltered": "Replogle RPE1 Essential",
}


def setup_theme() -> None:
    """Apply consistent seaborn/matplotlib theme for benchmark plots."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "figure.facecolor": "white",
            "axes.grid.axis": "y",
        }
    )
