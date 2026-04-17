"""Shared color palette for all paper figures.

Every plotting script should import ``MODEL_COLORS`` and ``MODEL_MARKERS`` from
this module so a given model has the same visual encoding across the paper.
Tabular foundation models share the ``swift.midnights`` blue family; other
model families use contrasting swift palettes (evermore orange, red, folklore
earth tones) so they are easily distinguishable.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import swiftascmaps  # noqa: F401 — registers swift.* cmaps

_midnights = plt.get_cmap("swift.midnights")
_evermore = plt.get_cmap("swift.evermore")
_red = plt.get_cmap("swift.red")
_folklore = plt.get_cmap("swift.folklore")

MODEL_COLORS: dict[str, tuple] = {
    # Tabular foundation models — blue family (close shades).
    "TabICL": _midnights(0.05),
    "TabPFN": _midnights(0.25),
    # Gradient-boosted trees — distinct warm orange.
    "CatBoost": _evermore(0.00),
    # Single-cell foundation model — distinct red.
    "STACK": _red(0.45),
    # Specialised perturbation predictors — earth/rose.
    "PRESAGE": _folklore(0.30),
    "scGPT": _folklore(0.60),
    "scLAMBDA": _evermore(0.15),
    "Prophet": _red(0.75),
    # Baselines — light neutrals from the midnights family.
    "Mean Baseline": _midnights(0.95),
    "Mean": _midnights(0.95),
    "Bootstrap": _midnights(0.78),
}

MODEL_MARKERS: dict[str, str] = {
    "TabICL": "o",
    "TabPFN": "^",
    "CatBoost": "D",
    "STACK": "s",
    "PRESAGE": "v",
    "scGPT": "X",
    "scLAMBDA": "P",
    "Prophet": "*",
    "Mean Baseline": "x",
    "Mean": "x",
    "Bootstrap": "+",
}


def color_for(label: str) -> tuple:
    """Strip trailing parenthesised qualifiers (e.g. ``" (OT)"``) and look up."""
    base = label.split(" (")[0]
    if base in MODEL_COLORS:
        return MODEL_COLORS[base]
    return MODEL_COLORS.get(label, (0.6, 0.6, 0.6, 1.0))


def marker_for(label: str) -> str:
    base = label.split(" (")[0]
    if base in MODEL_MARKERS:
        return MODEL_MARKERS[base]
    return MODEL_MARKERS.get(label, "o")
