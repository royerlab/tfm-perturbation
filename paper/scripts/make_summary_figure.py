"""Summary schematic: 3 experimental settings with matrix representations."""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

# ── Colors ──────────────────────────────────────────────────────────
TRAIN = "#a1c9f4"  # light blue — observed / train
TEST_FILL = "#ffb3b3"  # light red — unseen / to predict
TEST_EDGE = "#d62728"  # red dashed edge
PRED = "#98df8a"  # light green — predicted
EMBED = "#c5b0d5"  # lavender — embeddings / features
GRAY = "#e0e0e0"
WHITE = "#ffffff"
DARK = "#333333"
BLUE = "#4a7fb5"
ARROW = "#555555"
CELL_TRAIN = "#a1c9f4"
CELL_CTRL = "#e0e0e0"
CELL_PRED = "#98df8a"


def draw_matrix(
    ax,
    x,
    y,
    nrows,
    ncols,
    cell_w,
    cell_h,
    row_colors=None,
    edgecolor="#888888",
    lw=0.5,
    row_edge_colors=None,
    row_edge_styles=None,
    row_edge_lw=None,
):
    """Draw a grid of rectangles as a data matrix."""
    for r in range(nrows):
        for c in range(ncols):
            fc = row_colors[r] if row_colors else WHITE
            ec = row_edge_colors[r] if row_edge_colors else edgecolor
            ls = row_edge_styles[r] if row_edge_styles else "-"
            elw = row_edge_lw[r] if row_edge_lw else lw
            rect = Rectangle(
                (x + c * cell_w, y - r * cell_h),
                cell_w,
                cell_h,
                facecolor=fc,
                edgecolor=ec,
                linewidth=elw,
                linestyle=ls,
            )
            ax.add_patch(rect)


def curvy_arrow(ax, x0, y0, x1, y1, color=ARROW, lw=1.5, style="->"):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={
            "arrowstyle": f"{style},head_width=0.2,head_length=0.12",
            "color": color,
            "lw": lw,
            "connectionstyle": "arc3,rad=0.0",
        },
    )


def label(ax, x, y, text, fontsize=7, ha="center", va="center", color=DARK, **kw):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fontsize, color=color, **kw)


def bracket(ax, x, y0, y1, text, side="left", fontsize=6):
    """Draw a curly brace annotation."""
    xoff = -0.15 if side == "left" else 0.15
    ax.annotate(
        text,
        xy=(x + xoff, (y0 + y1) / 2),
        fontsize=fontsize,
        ha="center",
        va="center",
        color=DARK,
    )
    # Simple bracket lines
    ax.plot(
        [x, x + xoff * 0.4, x + xoff * 0.4, x],
        [y0, y0, y1, y1],
        color="#888888",
        lw=0.8,
        clip_on=False,
    )


# ── Figure: 3 panels side by side ──────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
for ax in axes:
    ax.set_xlim(-0.5, 7)
    ax.set_ylim(-1.5, 7.5)
    ax.set_aspect("equal")
    ax.axis("off")

# =====================================================================
# Panel A: Pseudobulk Prediction (5 Perturb-seq datasets)
# =====================================================================
ax = axes[0]
ax.set_title(
    "A   Pseudobulk Perturbation Prediction",
    fontsize=9,
    fontweight="bold",
    loc="left",
    pad=8,
)

# --- Expression matrix Y (perturbations × genes) ---
n_train, n_test, n_genes_y = 5, 3, 6
cw, ch = 0.38, 0.38
mx, my = 0.0, 6.5

# Train rows
train_colors = [TRAIN] * n_train
test_colors = [TEST_FILL] * n_test
train_edge = ["#888888"] * n_train
test_edge = [TEST_EDGE] * n_test
train_ls = ["-"] * n_train
test_ls = ["--"] * n_test
train_elw = [0.5] * n_train
test_elw = [1.2] * n_test

draw_matrix(
    ax,
    mx,
    my,
    n_train,
    n_genes_y,
    cw,
    ch,
    row_colors=train_colors,
    row_edge_colors=train_edge,
    row_edge_styles=train_ls,
    row_edge_lw=train_elw,
)
draw_matrix(
    ax,
    mx,
    my - n_train * ch - 0.08,
    n_test,
    n_genes_y,
    cw,
    ch,
    row_colors=test_colors,
    row_edge_colors=test_edge,
    row_edge_styles=test_ls,
    row_edge_lw=test_elw,
)

# Labels
label(
    ax,
    mx + n_genes_y * cw / 2,
    my + 0.25,
    "Gene expression (Y)",
    fontsize=6.5,
    fontweight="bold",
)
label(
    ax,
    mx - 0.3,
    my - n_train * ch / 2,
    "Train\npert.",
    fontsize=5.5,
    ha="right",
    color=BLUE,
)
label(
    ax,
    mx - 0.3,
    my - n_train * ch - 0.08 - n_test * ch / 2,
    "Unseen\npert.",
    fontsize=5.5,
    ha="right",
    color=TEST_EDGE,
    fontweight="bold",
)

# Question marks in test rows
for r in range(n_test):
    for c in range(n_genes_y):
        label(
            ax,
            mx + c * cw + cw / 2,
            my - n_train * ch - 0.08 - r * ch + ch / 2,
            "?",
            fontsize=7,
            color=TEST_EDGE,
            fontweight="bold",
        )

# --- Embedding matrix X (perturbations × features) ---
n_feat = 4
ex = mx + n_genes_y * cw + 0.6

draw_matrix(ax, ex, my, n_train, n_feat, cw, ch, row_colors=[EMBED] * n_train)
draw_matrix(
    ax,
    ex,
    my - n_train * ch - 0.08,
    n_test,
    n_feat,
    cw,
    ch,
    row_colors=[EMBED] * n_test,
)

label(
    ax,
    ex + n_feat * cw / 2,
    my + 0.25,
    "Embeddings (X)",
    fontsize=6.5,
    fontweight="bold",
)

# Embedding sources
label(
    ax,
    ex + n_feat * cw + 0.15,
    my - 0.4,
    "ESM",
    fontsize=4.5,
    ha="left",
    color="#666666",
)
label(
    ax,
    ex + n_feat * cw + 0.15,
    my - 0.8,
    "StringDB",
    fontsize=4.5,
    ha="left",
    color="#666666",
)
label(
    ax,
    ex + n_feat * cw + 0.15,
    my - 1.2,
    "BioGPT",
    fontsize=4.5,
    ha="left",
    color="#666666",
)
label(
    ax,
    ex + n_feat * cw + 0.15,
    my - 1.6,
    "...",
    fontsize=4.5,
    ha="left",
    color="#666666",
)

# --- Arrow to model ---
mid_x = (mx + n_genes_y * cw / 2 + ex + n_feat * cw / 2) / 2
y_bot = my - (n_train + n_test) * ch - 0.08
curvy_arrow(ax, mid_x, y_bot - 0.15, mid_x, y_bot - 0.7)

# --- Model box ---
box_y = y_bot - 1.4
box = FancyBboxPatch(
    (0.2, box_y),
    5.0,
    0.6,
    boxstyle="round,pad=0.08",
    facecolor=BLUE,
    edgecolor="none",
    alpha=0.9,
)
ax.add_patch(box)
label(
    ax,
    2.7,
    box_y + 0.3,
    "TabICL  /  TabPFN  /  CatBoost",
    fontsize=7.5,
    color="white",
    fontweight="bold",
)

# --- Arrow to predicted matrix ---
curvy_arrow(ax, mid_x, box_y, mid_x, box_y - 0.5)

# --- Predicted Y (test rows filled green) ---
py = box_y - 0.5 - n_test * ch
draw_matrix(
    ax,
    mx,
    py + n_test * ch,
    n_test,
    n_genes_y,
    cw,
    ch,
    row_colors=[PRED] * n_test,
    row_edge_colors=[TEST_EDGE] * n_test,
    row_edge_styles=["-"] * n_test,
    row_edge_lw=[1.0] * n_test,
)
label(
    ax,
    mx + n_genes_y * cw / 2,
    py - 0.15,
    "Predicted expression",
    fontsize=6,
    color="#2ca02c",
    fontweight="bold",
)

# --- Evaluation ---
label(
    ax,
    mid_x,
    py - 0.6,
    "Rel. MSE  ·  Cosine  ·  AUROC  ·  Recall@10",
    fontsize=5.5,
    color="#666666",
    style="italic",
)
label(ax, mid_x, py - 0.95, "5 datasets  ×  5-fold CV", fontsize=5.5, color="#999999")

# =====================================================================
# Panel B: CD4 GW Genome-wide Screen
# =====================================================================
ax = axes[1]
ax.set_title(
    "B   Genome-wide CD4$^+$ T cell Screen",
    fontsize=9,
    fontweight="bold",
    loc="left",
    pad=8,
)

# --- Larger matrix (many perturbations, guide-level) ---
n_train_b, n_test_b, n_genes_b = 7, 3, 6
mx_b, my_b = 0.8, 6.5

draw_matrix(
    ax, mx_b, my_b, n_train_b, n_genes_b, cw, ch, row_colors=[TRAIN] * n_train_b
)
draw_matrix(
    ax,
    mx_b,
    my_b - n_train_b * ch - 0.08,
    n_test_b,
    n_genes_b,
    cw,
    ch,
    row_colors=[TEST_FILL] * n_test_b,
    row_edge_colors=[TEST_EDGE] * n_test_b,
    row_edge_styles=["--"] * n_test_b,
    row_edge_lw=[1.2] * n_test_b,
)

label(
    ax,
    mx_b + n_genes_b * cw / 2,
    my_b + 0.25,
    "Guide-level pseudobulk logFC",
    fontsize=6.5,
    fontweight="bold",
)
label(
    ax,
    mx_b - 0.3,
    my_b - n_train_b * ch / 2,
    "Train\nguides",
    fontsize=5.5,
    ha="right",
    color=BLUE,
)
label(
    ax,
    mx_b - 0.3,
    my_b - n_train_b * ch - 0.08 - n_test_b * ch / 2,
    "Unseen\nguides",
    fontsize=5.5,
    ha="right",
    color=TEST_EDGE,
    fontweight="bold",
)

# Question marks
for r in range(n_test_b):
    for c in range(n_genes_b):
        label(
            ax,
            mx_b + c * cw + cw / 2,
            my_b - n_train_b * ch - 0.08 - r * ch + ch / 2,
            "?",
            fontsize=7,
            color=TEST_EDGE,
            fontweight="bold",
        )

# Annotation: ~10k perturbations, genome-wide
label(
    ax,
    mx_b + n_genes_b * cw + 0.3,
    my_b - 1.0,
    "~10,000\ngenes\ntargeted",
    fontsize=5.5,
    ha="left",
    color="#666666",
    style="italic",
)

# --- Donor split ---
y_donor = my_b - (n_train_b + n_test_b) * ch - 0.08 - 0.5
for j, donor_label in enumerate(["Donor 1", "Donor 2"]):
    dx = mx_b + j * 2.2
    box = FancyBboxPatch(
        (dx, y_donor),
        1.8,
        0.45,
        boxstyle="round,pad=0.06",
        facecolor="#fff3e0",
        edgecolor="#d95f02",
        linewidth=1.0,
    )
    ax.add_patch(box)
    label(
        ax,
        dx + 0.9,
        y_donor + 0.22,
        donor_label,
        fontsize=6.5,
        fontweight="bold",
        color="#d95f02",
    )

# Arrow
curvy_arrow(
    ax, mx_b + n_genes_b * cw / 2, y_donor, mx_b + n_genes_b * cw / 2, y_donor - 0.5
)

# --- Model box ---
box_yb = y_donor - 1.2
box = FancyBboxPatch(
    (0.3, box_yb),
    5.5,
    0.6,
    boxstyle="round,pad=0.08",
    facecolor=BLUE,
    edgecolor="none",
    alpha=0.9,
)
ax.add_patch(box)
label(
    ax,
    3.05,
    box_yb + 0.3,
    "TabICL · TabPFN · CatBoost · PRESAGE · scGPT · scLAMBDA",
    fontsize=5.8,
    color="white",
    fontweight="bold",
)

# Arrow + eval
curvy_arrow(ax, 3.05, box_yb, 3.05, box_yb - 0.5)
label(
    ax,
    3.05,
    box_yb - 0.75,
    "PRESAGE Evaluation  ·  5-fold CV per donor",
    fontsize=5.5,
    color="#666666",
    style="italic",
)
label(
    ax,
    3.05,
    box_yb - 1.1,
    "Challenge: weak effects, low signal, donor variability",
    fontsize=5,
    color="#999999",
    style="italic",
)

# =====================================================================
# Panel C: Cell-level Cross-cell-type Prediction
# =====================================================================
ax = axes[2]
ax.set_title(
    "C   Cell-level Cross-cell-type Prediction",
    fontsize=9,
    fontweight="bold",
    loc="left",
    pad=8,
)

# --- Source: single-cell matrix (cells × genes) for cell type A ---
n_cells_train, n_genes_c = 6, 5
mx_c, my_c = 0.0, 6.5

draw_matrix(
    ax,
    mx_c,
    my_c,
    n_cells_train,
    n_genes_c,
    cw,
    ch,
    row_colors=[CELL_TRAIN] * n_cells_train,
)

label(
    ax,
    mx_c + n_genes_c * cw / 2,
    my_c + 0.25,
    "Source: T cells (all drugs)",
    fontsize=6.5,
    fontweight="bold",
)
label(
    ax,
    mx_c - 0.15,
    my_c - n_cells_train * ch / 2,
    "cells",
    fontsize=5.5,
    ha="right",
    color=BLUE,
    rotation=90,
)

# --- Target: control cells only (different cell type) ---
n_cells_target = 4
tx = mx_c + n_genes_c * cw + 0.8

draw_matrix(
    ax,
    tx,
    my_c,
    n_cells_target,
    n_genes_c,
    cw,
    ch,
    row_colors=[CELL_CTRL] * n_cells_target,
)

label(
    ax,
    tx + n_genes_c * cw / 2,
    my_c + 0.25,
    "Target: NK/B/Myeloid (DMSO)",
    fontsize=6,
    fontweight="bold",
)
label(
    ax,
    tx - 0.15,
    my_c - n_cells_target * ch / 2,
    "ctrl\ncells",
    fontsize=5.5,
    ha="right",
    color="#888888",
    rotation=0,
)

# Unseen cell type annotation
unseen_box = FancyBboxPatch(
    (tx - 0.05, my_c - n_cells_target * ch - 0.05),
    n_genes_c * cw + 0.1,
    n_cells_target * ch + 0.1,
    boxstyle="round,pad=0.03",
    facecolor="none",
    edgecolor=TEST_EDGE,
    linewidth=1.2,
    linestyle="--",
)
ax.add_patch(unseen_box)
label(
    ax,
    tx + n_genes_c * cw / 2,
    my_c - n_cells_target * ch - 0.25,
    "unseen cell type",
    fontsize=5.5,
    color=TEST_EDGE,
    fontweight="bold",
)

# --- Arrows down ---
y_mid = my_c - max(n_cells_train, n_cells_target) * ch - 0.6
curvy_arrow(
    ax, mx_c + n_genes_c * cw / 2, my_c - n_cells_train * ch - 0.1, 2.0, y_mid + 0.1
)
curvy_arrow(
    ax, tx + n_genes_c * cw / 2, my_c - n_cells_target * ch - 0.35, 4.5, y_mid + 0.1
)

# --- Pseudobulk model ---
box_left = FancyBboxPatch(
    (0.5, y_mid - 0.5),
    2.5,
    0.5,
    boxstyle="round,pad=0.06",
    facecolor=BLUE,
    edgecolor="none",
    alpha=0.9,
)
ax.add_patch(box_left)
label(
    ax,
    1.75,
    y_mid - 0.25,
    "TabICL\nPseudobulk Model",
    fontsize=6.5,
    color="white",
    fontweight="bold",
)

# --- Predicted mean shift ---
label(ax, 3.5, y_mid - 0.25, "+", fontsize=14, color=DARK)

# --- Control cells box ---
box_right = FancyBboxPatch(
    (3.8, y_mid - 0.5),
    2.5,
    0.5,
    boxstyle="round,pad=0.06",
    facecolor=CELL_CTRL,
    edgecolor="#888888",
    linewidth=0.8,
)
ax.add_patch(box_right)
label(
    ax,
    5.05,
    y_mid - 0.25,
    "Control cells\n(target type)",
    fontsize=6.5,
    color=DARK,
    fontweight="bold",
)

# --- Arrow to OT ---
ot_y = y_mid - 1.3
curvy_arrow(ax, 3.3, y_mid - 0.5, 3.3, ot_y + 0.45)

# --- OT matching box ---
ot_box = FancyBboxPatch(
    (0.8, ot_y - 0.15),
    5.0,
    0.55,
    boxstyle="round,pad=0.08",
    facecolor="#66c2a5",
    edgecolor="none",
    alpha=0.85,
)
ax.add_patch(ot_box)
label(
    ax,
    3.3,
    ot_y + 0.18,
    "Optimal Transport Matching",
    fontsize=7,
    color="white",
    fontweight="bold",
)
label(
    ax,
    3.3,
    ot_y - 0.02,
    r"$\hat{x}_i^p = x_i^{\mathrm{ctrl}} + T_{\pi^*}(x_i^{\mathrm{ctrl}})$",
    fontsize=7,
    color="white",
)

# --- Arrow to predicted cells ---
pred_y = ot_y - 0.8
curvy_arrow(ax, 3.3, ot_y - 0.15, 3.3, pred_y + 0.15)

# --- Predicted single cells (green matrix) ---
n_pred_cells = 4
draw_matrix(
    ax,
    1.5,
    pred_y + n_pred_cells * ch,
    n_pred_cells,
    n_genes_c,
    cw,
    ch,
    row_colors=[CELL_PRED] * n_pred_cells,
    row_edge_colors=[TEST_EDGE] * n_pred_cells,
    row_edge_styles=["-"] * n_pred_cells,
    row_edge_lw=[0.8] * n_pred_cells,
)

label(
    ax,
    1.5 + n_genes_c * cw / 2,
    pred_y - 0.15,
    "Predicted perturbed cells",
    fontsize=6,
    color="#2ca02c",
    fontweight="bold",
)

# --- Eval ---
label(
    ax,
    3.3,
    pred_y - 0.55,
    "Pearson $\\Delta$  ·  $R^2$  ·  3 donors × 3 cell types",
    fontsize=5.5,
    color="#666666",
    style="italic",
)

# ── Legend ───────────────────────────────────────────────────────────
# Add a small legend at the bottom
legend_elements = [
    mpatches.Patch(facecolor=TRAIN, edgecolor="#888888", label="Observed (train)"),
    mpatches.Patch(
        facecolor=TEST_FILL, edgecolor=TEST_EDGE, linestyle="--", label="Unseen (test)"
    ),
    mpatches.Patch(facecolor=PRED, edgecolor=TEST_EDGE, label="Predicted"),
    mpatches.Patch(
        facecolor=EMBED, edgecolor="#888888", label="Perturbation embeddings"
    ),
]
fig.legend(
    handles=legend_elements,
    loc="lower center",
    ncol=4,
    fontsize=7,
    frameon=True,
    fancybox=True,
    framealpha=0.9,
    bbox_to_anchor=(0.5, -0.02),
)

fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig("paper/figures/summary_figure.pdf", bbox_inches="tight", dpi=300)
fig.savefig("paper/figures/summary_figure.png", bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved paper/figures/summary_figure.{pdf,png}")
