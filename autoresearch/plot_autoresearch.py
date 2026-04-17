#!/usr/bin/env python
"""Plot Autoresearch Progress: running best MSE across experiments."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

KEPT_STATUSES = {"baseline", "keep"}


def _detect_columns(
    df: pd.DataFrame, metric: str = "val",
) -> tuple[str, str, str, bool]:
    """Auto-detect metric, description, and ID column names.

    Returns (metric_col, desc_col, id_col, higher_is_better).
    """
    higher_is_better = False
    if f"{metric}_mse_top20" in df.columns:
        metric_col = f"{metric}_mse_top20"
    elif f"{metric}_mse" in df.columns:
        metric_col = f"{metric}_mse"
    elif f"{metric}_r2" in df.columns:
        metric_col = f"{metric}_r2"
        higher_is_better = True
    else:
        raise KeyError(f"No metric column found for '{metric}' split. "
                       f"Available columns: {list(df.columns)}")
    if "description" in df.columns:
        desc_col = "description"
    elif "exp_type" in df.columns:
        desc_col = "exp_type"
    elif "key_params" in df.columns:
        desc_col = "key_params"
    else:
        desc_col = None
    if "id" in df.columns:
        id_col = "id"
    elif "exp_id" in df.columns:
        id_col = "exp_id"
    else:
        id_col = None
    return metric_col, desc_col, id_col, higher_is_better


def _compute_pareto(
    kept: pd.DataFrame, metric_col: str, higher_is_better: bool = False,
) -> pd.DataFrame:
    """Compute running-best (Pareto frontier) from kept experiments."""
    vals = kept[metric_col].values
    if higher_is_better:
        running_best = np.maximum.accumulate(vals)
        is_new_best = np.concatenate(
            [[True], vals[1:] > running_best[:-1]],
        )
    else:
        running_best = np.minimum.accumulate(vals)
        is_new_best = np.concatenate(
            [[True], vals[1:] < running_best[:-1]],
        )
    return kept[is_new_best]


def _is_plottable(tsv_path: Path) -> bool:
    """Check if a TSV has the experiment-tracking schema needed for plotting."""
    try:
        df = pd.read_csv(tsv_path, sep="\t", comment="#", nrows=3)
    except Exception:
        return False
    has_status = "status" in df.columns
    has_mse = any(
        c for c in df.columns
        if c.endswith(("_mse_top20", "_mse", "_r2"))
    )
    has_desc = any(
        c in df.columns for c in ("description", "exp_type", "key_params")
    )
    return has_status and has_mse and has_desc


def _discover_plottable_tsvs(root: Path) -> list[Path]:
    """Recursively find all plottable TSV files under root."""
    return [t for t in sorted(root.rglob("*.tsv")) if _is_plottable(t)]


def plot_tsv(tsv_path: Path, metric: str = "val") -> None:
    """Plot autoresearch progress from a single TSV file."""
    df = pd.read_csv(tsv_path, sep="\t", comment="#")
    metric_col, desc_col, id_col, higher_is_better = _detect_columns(
        df, metric=metric,
    )
    direction = "higher is better" if higher_is_better else "lower is better"

    df = df[(df["status"] != "crash") & (df[metric_col] > 0)].copy()

    if id_col:
        df = df.sort_values(id_col).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
        df["_id"] = df.index
        id_col = "_id"

    multi_dataset = "dataset" in df.columns

    # --- Plot ---
    sns.set_theme(style="whitegrid", font_scale=1.1)

    if multi_dataset:
        datasets = df["dataset"].unique()
        n_ds = len(datasets)
        palette = sns.color_palette("tab10", n_colors=n_ds)
        color_map = dict(zip(datasets, palette))

        fig, axes = plt.subplots(1, n_ds, figsize=(8 * n_ds, 10), sharey=False)
        if n_ds == 1:
            axes = [axes]

        for ax, ds in zip(axes, datasets):
            ds_df = df[df["dataset"] == ds].copy()
            ds_df = ds_df.reset_index(drop=True)
            ds_df["_ds_id"] = ds_df.index

            kept = ds_df[ds_df["status"].isin(KEPT_STATUSES)].copy()
            discarded = ds_df[ds_df["status"] == "discard"]
            color = color_map[ds]

            # Discarded (gray)
            ax.scatter(
                discarded["_ds_id"], discarded[metric_col],
                c="silver", s=60, alpha=0.6, zorder=2, edgecolors="none",
                label="Discarded",
            )
            # Kept
            ax.scatter(
                kept["_ds_id"], kept[metric_col],
                color=color, s=80, alpha=0.9, zorder=3,
                edgecolors="white", linewidths=0.5, label="Kept",
            )
            # Pareto
            pareto = _compute_pareto(kept, metric_col, higher_is_better)
            ax.step(
                pareto["_ds_id"], pareto[metric_col],
                where="post", color=color, linewidth=2, alpha=0.7, zorder=2.5,
                label="Running best",
            )
            for _, row in pareto.iterrows():
                ax.annotate(
                    row[desc_col],
                    xy=(row["_ds_id"], row[metric_col]),
                    xytext=(6, -8), textcoords="offset points",
                    fontsize=7.5, ha="left", va="top",
                    color=color, alpha=0.85,
                    rotation=30, rotation_mode="anchor",
                )

            # Per-subplot y-clipping
            if higher_is_better:
                y_min = ds_df[metric_col].quantile(0.05) * 0.98
                y_max = pareto[metric_col].max() + 0.015
            else:
                y_max = ds_df[metric_col].quantile(0.95) * 1.02
                y_min = pareto[metric_col].min() - 0.015
            ax.set_ylim(y_min, y_max)

            ax.set_title(ds, fontsize=14, fontweight="bold", color=color)
            ax.set_xlabel("Experiment #", fontsize=13)
            ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
            sns.despine(ax=ax, left=False, bottom=True)

        axes[0].set_ylabel(f"{metric_col} ({direction})", fontsize=13)
        n_total = len(df)
        fig.suptitle(
            f"Autoresearch Progress: {n_total} Experiments across {n_ds} Datasets",
            fontsize=15, fontweight="bold",
        )
    else:
        fig, ax = plt.subplots(figsize=(22, 10))
        kept = df[df["status"].isin(KEPT_STATUSES)].copy()
        discarded = df[df["status"] == "discard"]
        pareto = _compute_pareto(kept, metric_col, higher_is_better)

        ax.scatter(
            discarded[id_col], discarded[metric_col],
            c="silver", s=60, alpha=0.6, zorder=2, label="Discarded", edgecolors="none",
        )
        ax.scatter(
            kept[id_col], kept[metric_col],
            c="#2ca02c", s=80, alpha=0.9, zorder=3, label="Kept",
            edgecolors="white", linewidths=0.5,
        )
        ax.step(
            pareto[id_col], pareto[metric_col],
            where="post", color="#2ca02c", linewidth=2, alpha=0.7, zorder=2.5,
            label="Running best",
        )
        for _, row in pareto.iterrows():
            ax.annotate(
                row[desc_col],
                xy=(row[id_col], row[metric_col]),
                xytext=(6, -8), textcoords="offset points",
                fontsize=7.5, ha="left", va="top",
                color="#1a7a1a", alpha=0.85,
                rotation=30, rotation_mode="anchor",
            )

        # Clip y-axis
        if higher_is_better:
            y_min = df[metric_col].quantile(0.05) * 0.98
            y_max = pareto[metric_col].max() + 0.015
        else:
            y_max = df[metric_col].quantile(0.95) * 1.02
            y_min = pareto[metric_col].min() - 0.015
        ax.set_ylim(y_min, y_max)

        n_total = len(df)
        ax.set_xlabel("Experiment #", fontsize=13)
        ax.set_ylabel(f"{metric_col} ({direction})", fontsize=13)
        ax.set_title(
            f"Autoresearch Progress: {n_total} Experiments",
            fontsize=15, fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=11, framealpha=0.9)
        sns.despine(ax=ax, left=False, bottom=True)

    plt.tight_layout()

    # --- Save ---
    suffix = f"_{metric}" if metric != "val" else ""
    out_stem = tsv_path.parent / f"{tsv_path.stem}{suffix}"
    fig.savefig(f"{out_stem}.png", dpi=150, bbox_inches="tight")
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    click.echo(f"Saved: {out_stem}.png")
    click.echo(f"Saved: {out_stem}.pdf")
    plt.close(fig)


@click.command()
@click.argument("path", default=".", type=click.Path(exists=True))
@click.option("--metric", type=click.Choice(["val", "test"]), default="val", help="Which split to plot (val or test).")
def main(path: str, metric: str) -> None:
    """Plot autoresearch progress from a TSV file or discover projects in a directory."""
    target = Path(path)

    if target.is_file():
        plot_tsv(target, metric=metric)
    else:
        tsvs = _discover_plottable_tsvs(target)
        if not tsvs:
            click.echo(f"No plottable TSV files found under {target}")
            return
        click.echo(f"Found {len(tsvs)} plottable TSV(s) under {target}:")
        for tsv in tsvs:
            click.echo(f"  Plotting {tsv.relative_to(target)} ...")
            plot_tsv(tsv, metric=metric)
        click.echo("Done.")


if __name__ == "__main__":
    main()
