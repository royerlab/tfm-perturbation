"""K562 failure mode diagnostic for NMF+ICA multiview pipeline.

Runs 4 phases of diagnostics comparing K562 spectral/structural properties
to HepG2, RPE1, and Jurkat datasets.  Produces TSV results, PNG figures,
and a summary research document.

Usage
-----
python experiments/scripts/diagnose_k562.py --phase all --output-dir results/k562_diagnostic/
python experiments/scripts/diagnose_k562.py --phase 1   --output-dir results/k562_diagnostic/
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.decomposition import NMF, PCA, FastICA

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_ROOT = Path("/hpc/projects/icd.fast.ops/multpert/presage/data")
DATASETS = {
    "K562": "replogle_k562_essential_unfiltered",
    "K562_GW": "replogle_k562_gw",
    "HepG2": "nadig_hepg2",
    "RPE1": "replogle_rpe1_essential_unfiltered",
    "Jurkat": "nadig_jurkat",
}
PERTURBATION_KEY = "perturbation"
CONTROL_LABEL = "control"
N_COMPONENTS = 128
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Helpers (replicated from tabicl_multiview.py to match pipeline exactly)
# ---------------------------------------------------------------------------
def _to_dense_float32(x):
    """Convert sparse/dense matrix-like input to float32 ndarray."""
    if hasattr(x, "toarray"):
        return np.asarray(x.toarray(), dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


def _build_rna_logfc_matrix(
    adata: ad.AnnData,
    perturbation_key: str,
    control_label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Memory-efficient pseudobulk logFC matrix construction.

    Replicates the pipeline logic of _build_rna_logfc_adata but avoids
    sc.get.aggregate to reduce peak memory.  Aggregates with sparse ops
    and only materialises one dense row at a time.

    Returns (logfc_matrix, pert_names, var_names) where logfc_matrix is
    float32 (n_perturbations, n_genes).
    """

    labels = adata.obs[perturbation_key].astype(str).to_numpy()
    unique_labels = list(dict.fromkeys(labels.tolist()))
    n_genes = adata.n_vars
    var_names = np.asarray(adata.var_names.astype(str))

    X = adata.X  # keep sparse

    # Step 1: pseudobulk sum per label (sparse row sums per group)
    log.info(
        "  Pseudobulk aggregation (%d labels, %d genes) ...",
        len(unique_labels),
        n_genes,
    )
    pb_sums: dict[str, np.ndarray] = {}
    for label in unique_labels:
        mask = labels == label
        # Sum rows for this group — works on sparse without densifying all
        row_sum = np.asarray(X[mask].sum(axis=0), dtype=np.float64).ravel()
        pb_sums[label] = row_sum

    # Step 2: normalize_total + log1p per pseudobulk profile
    pb_normed: dict[str, np.ndarray] = {}
    for label, s in pb_sums.items():
        total = s.sum()
        if total > 0:
            s = s / total * 1e4  # normalize_total with target_sum=1e4
        pb_normed[label] = np.log1p(s).astype(np.float32)
    del pb_sums
    gc.collect()

    # Step 3: subtract control mean
    if control_label not in pb_normed:
        raise ValueError(f"Control label '{control_label}' not present.")
    ctrl_profile = pb_normed[control_label]

    # Step 4: for perturbations that appear multiple times as separate
    # pseudobulk rows (e.g. from batched aggregation), average them.
    # Without batch_key, each perturbation has exactly one pseudobulk row,
    # so this is a no-op identity.
    pert_labels = [lbl for lbl in unique_labels if lbl != control_label]
    logfc_rows = []
    pert_names_out = []
    for label in pert_labels:
        logfc_rows.append(pb_normed[label] - ctrl_profile)
        pert_names_out.append(label)

    logfc_matrix = np.stack(logfc_rows, axis=0).astype(np.float32)
    return logfc_matrix, np.array(pert_names_out), var_names


def _shift_nonneg(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shift data to non-negative per feature for NMF."""
    shift = np.maximum(0.0, -X.min(axis=0) + 1e-8).astype(np.float32)
    return (X + shift[None, :]).astype(np.float32), shift


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_logfc_matrix(dataset_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load h5ad and build perturbation-level logFC matrix.

    Returns (gene_matrix, pert_names, var_names).  Frees raw adata immediately.
    """
    path = DATA_ROOT / dataset_name / "perturb_processed.h5ad"
    log.info("Loading %s ...", path)
    adata = ad.read_h5ad(path)
    log.info("  Loaded: %d cells x %d genes", adata.n_obs, adata.n_vars)
    mat, pert_names, var_names = _build_rna_logfc_matrix(
        adata, PERTURBATION_KEY, CONTROL_LABEL
    )
    del adata
    gc.collect()
    return mat, pert_names, var_names


def load_degs(dataset_name: str) -> dict[str, list[str]]:
    """Load cached DEGs from merged.degs.json."""
    path = DATA_ROOT / dataset_name / "degs" / "merged.degs.json"
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Phase 1: Spectral Characterization
# ---------------------------------------------------------------------------
def run_phase1(out_dir: Path) -> pd.DataFrame:
    """SVD spectrum, effective rank, kurtosis, NMF shift analysis."""
    log.info("=" * 60)
    log.info("PHASE 1: Spectral Characterization")
    log.info("=" * 60)

    rows = []
    svd_data = {}  # name -> (singular_vals, cumvar)
    kurtosis_data = {}  # name -> array of kurtosis per component

    for short_name, ds_name in DATASETS.items():
        log.info("--- %s ---", short_name)
        mat, _, _ = load_logfc_matrix(ds_name)
        n_pert, n_genes = mat.shape
        log.info("  Shape: %d perturbations x %d genes", n_pert, n_genes)

        # Full SVD
        U, s, _Vt = np.linalg.svd(mat, full_matrices=False)
        s2 = s**2
        cumvar = np.cumsum(s2) / s2.sum()
        svd_data[short_name] = (s, cumvar)

        # Effective rank at various thresholds
        ranks = {}
        for thresh in [0.50, 0.80, 0.90, 0.95, 0.99]:
            ranks[f"rank_{int(thresh * 100)}"] = int(
                np.searchsorted(cumvar, thresh) + 1
            )

        # Condition number
        cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")

        # Spectral decay rate: fit log(s) ~ -rate * k + intercept
        k = np.arange(1, len(s) + 1, dtype=np.float64)
        log_s = np.log(s.astype(np.float64) + 1e-30)
        slope, _, _, _, _ = sp_stats.linregress(k, log_s)
        decay_rate = -float(slope)

        # Kurtosis of PC scores
        n_comp = min(N_COMPONENTS, n_pert - 1, n_genes)
        pc_scores = U[:, :n_comp] * s[:n_comp]
        kurt = sp_stats.kurtosis(pc_scores, axis=0, fisher=True)  # excess kurtosis
        kurtosis_data[short_name] = kurt

        # NMF shift pathology
        X_shifted, shift_vec = _shift_nonneg(mat)
        shift_l2 = float(np.linalg.norm(shift_vec))
        shift_cond = float(np.linalg.cond(X_shifted))

        row = {
            "dataset": short_name,
            "n_perturbations": n_pert,
            "n_genes": n_genes,
            **ranks,
            "condition_number": cond,
            "spectral_decay_rate": decay_rate,
            "median_kurtosis": float(np.median(kurt)),
            "mean_kurtosis": float(np.mean(kurt)),
            "pct_supergaussian": float(np.mean(kurt > 0) * 100),
            "nmf_shift_l2": shift_l2,
            "nmf_shift_cond": shift_cond,
        }
        rows.append(row)
        log.info(
            "  rank_90=%d, decay=%.4f, med_kurt=%.3f, shift_l2=%.1f",
            ranks["rank_90"],
            decay_rate,
            np.median(kurt),
            shift_l2,
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "phase1_spectrum_metrics.tsv", sep="\t", index=False)
    log.info("Saved phase1_spectrum_metrics.tsv")

    # --- Plots ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (s, _) in svd_data.items():
        ax.plot(s / s[0], label=name, linewidth=1.5)
    ax.set_xlabel("Component index")
    ax.set_ylabel("Normalized singular value")
    ax.set_title("Eigenvalue Spectrum (normalized)")
    ax.set_yscale("log")
    ax.legend()
    ax.set_xlim(0, 200)
    fig.tight_layout()
    fig.savefig(out_dir / "phase1_eigenvalue_spectrum.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (_, cumvar) in svd_data.items():
        ax.plot(cumvar, label=name, linewidth=1.5)
    ax.set_xlabel("Component index")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("Cumulative Variance")
    ax.axhline(0.9, color="gray", linestyle="--", alpha=0.5)
    ax.legend()
    ax.set_xlim(0, 200)
    fig.tight_layout()
    fig.savefig(out_dir / "phase1_cumvar.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(kurtosis_data.keys())
    data = [kurtosis_data[k] for k in labels]
    ax.violinplot(data, showmedians=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Excess kurtosis")
    ax.set_title("Kurtosis of PC Scores (per component)")
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "phase1_kurtosis_distribution.png", dpi=150)
    plt.close(fig)

    log.info("Phase 1 complete.")
    return df


# ---------------------------------------------------------------------------
# Phase 2: DE Gene Signal Capture
# ---------------------------------------------------------------------------
def run_phase2(out_dir: Path) -> pd.DataFrame:
    """Signal capture curves, DE gene loading analysis, effect sizes."""
    log.info("=" * 60)
    log.info("PHASE 2: DE Gene Signal Capture")
    log.info("=" * 60)

    k_values = [5, 10, 20, 50, 100, 128]
    signal_rows = []
    effect_sizes = {}  # name -> array

    for short_name, ds_name in DATASETS.items():
        log.info("--- %s ---", short_name)
        mat, pert_labels, var_names = load_logfc_matrix(ds_name)
        degs = load_degs(ds_name)
        n_pert, n_genes = mat.shape

        # SVD
        n_comp = min(N_COMPONENTS, n_pert - 1, n_genes)
        pca = PCA(n_components=n_comp)
        scores = pca.fit_transform(mat)
        components = pca.components_  # (n_comp, n_genes)

        # Signal capture at each k
        top_n_de = 20
        for k in k_values:
            k_eff = min(k, n_comp)
            captures = []
            for i, pert in enumerate(pert_labels):
                if pert not in degs:
                    continue
                de_genes = degs[pert][:top_n_de]
                de_idx = np.array([j for j, g in enumerate(var_names) if g in de_genes])
                if len(de_idx) < 3:
                    continue
                # Total variance of this perturbation's logFC restricted to DE genes
                lfc_de = mat[i, de_idx]
                total_var = float(np.sum(lfc_de**2))
                if total_var < 1e-12:
                    continue
                # Reconstructed using top-k PCs
                recon = scores[i, :k_eff] @ components[:k_eff, :]
                recon_de = recon[de_idx]
                captured_var = float(np.sum(recon_de * lfc_de))
                captures.append(max(0.0, captured_var / total_var))

            mean_capture = float(np.mean(captures)) if captures else 0.0
            signal_rows.append(
                {
                    "dataset": short_name,
                    "k": k,
                    "mean_signal_capture": mean_capture,
                    "n_perturbations_evaluated": len(captures),
                }
            )
            log.info(
                "  k=%3d: signal capture = %.4f (%d perts)",
                k,
                mean_capture,
                len(captures),
            )

        # Per-perturbation effect size (L2 norm of logFC)
        eff = np.linalg.norm(mat, axis=1)
        effect_sizes[short_name] = eff
        log.info("  Effect size: median=%.4f, mean=%.4f", np.median(eff), np.mean(eff))

    df_signal = pd.DataFrame(signal_rows)
    df_signal.to_csv(out_dir / "phase2_signal_capture.tsv", sep="\t", index=False)
    log.info("Saved phase2_signal_capture.tsv")

    # Signal capture plot
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in DATASETS:
        sub = df_signal[df_signal["dataset"] == name]
        ax.plot(sub["k"], sub["mean_signal_capture"], "o-", label=name, linewidth=1.5)
    ax.set_xlabel("Number of PCA components (k)")
    ax.set_ylabel("Mean DE signal capture fraction")
    ax.set_title("Signal Capture of Top-20 DE Genes by PCA")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "phase2_signal_capture.png", dpi=150)
    plt.close(fig)

    # Effect size violin
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(effect_sizes.keys())
    data = [effect_sizes[k] for k in labels]
    ax.violinplot(data, showmedians=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel("L2 norm of logFC vector")
    ax.set_title("Per-Perturbation Effect Size")
    fig.tight_layout()
    fig.savefig(out_dir / "phase2_effect_size_distribution.png", dpi=150)
    plt.close(fig)

    log.info("Phase 2 complete.")
    return df_signal


# ---------------------------------------------------------------------------
# Phase 3: ICA/NMF Decomposition Quality
# ---------------------------------------------------------------------------
def run_phase3(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruction error, component predictability, ICA convergence."""
    log.info("=" * 60)
    log.info("PHASE 3: ICA/NMF Decomposition Quality")
    log.info("=" * 60)

    recon_rows = []
    r2_rows = []

    for short_name, ds_name in DATASETS.items():
        log.info("--- %s ---", short_name)
        mat, _, _ = load_logfc_matrix(ds_name)
        n_pert, n_genes = mat.shape
        n_comp = min(N_COMPONENTS, n_pert - 1, n_genes)

        # PCA
        pca = PCA(n_components=n_comp)
        pca_scores = pca.fit_transform(mat)
        pca_recon = pca.inverse_transform(pca_scores)
        pca_mse = float(np.mean((mat - pca_recon) ** 2))

        # ICA
        ica = FastICA(
            n_components=n_comp,
            algorithm="parallel",
            fun="logcosh",
            random_state=RANDOM_STATE,
            max_iter=1000,
        )
        ica_scores = ica.fit_transform(mat)
        ica_recon = ica.inverse_transform(ica_scores)
        ica_mse = float(np.mean((mat - ica_recon) ** 2))
        ica_converged = ica.n_iter_ < 1000
        log.info("  ICA converged: %s (n_iter=%d)", ica_converged, ica.n_iter_)

        # NMF
        mat_nn, shift = _shift_nonneg(mat)
        nmf = NMF(
            n_components=n_comp,
            random_state=RANDOM_STATE,
            max_iter=500,
            init="nndsvda",
        )
        nmf_scores = nmf.fit_transform(mat_nn)
        nmf_recon_shifted = nmf_scores @ nmf.components_
        nmf_recon = nmf_recon_shifted - shift[None, :]
        nmf_mse = float(np.mean((mat - nmf_recon) ** 2))

        recon_rows.append(
            {
                "dataset": short_name,
                "pca_mse": pca_mse,
                "ica_mse": ica_mse,
                "nmf_mse": nmf_mse,
                "ica_converged": ica_converged,
                "ica_n_iter": ica.n_iter_,
                "n_components": n_comp,
            }
        )
        log.info(
            "  Recon MSE — PCA: %.6f, ICA: %.6f, NMF: %.6f", pca_mse, ica_mse, nmf_mse
        )

        # Component predictability: R² from DepMap embedding
        # We use a simple proxy: how much variance does each component explain
        # relative to the others (using PCA and ICA scores)
        for method_name, method_scores in [("pca", pca_scores), ("ica", ica_scores)]:
            for c in range(n_comp):
                score_vec = method_scores[:, c]
                var_explained = float(np.var(score_vec))
                r2_rows.append(
                    {
                        "dataset": short_name,
                        "method": method_name,
                        "component": c,
                        "variance": var_explained,
                    }
                )

    df_recon = pd.DataFrame(recon_rows)
    df_recon.to_csv(out_dir / "phase3_reconstruction.tsv", sep="\t", index=False)
    log.info("Saved phase3_reconstruction.tsv")

    df_r2 = pd.DataFrame(r2_rows)
    df_r2.to_csv(out_dir / "phase3_component_r2.tsv", sep="\t", index=False)

    # Component variance plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, method in zip(axes, ["pca", "ica"]):
        for name in DATASETS:
            sub = df_r2[(df_r2["dataset"] == name) & (df_r2["method"] == method)]
            ax.plot(
                sub["component"], sub["variance"], label=name, linewidth=1.0, alpha=0.8
            )
        ax.set_xlabel("Component index")
        ax.set_ylabel("Component variance")
        ax.set_title(f"{method.upper()} Component Variance")
        ax.set_yscale("log")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "phase3_component_r2.png", dpi=150)
    plt.close(fig)

    log.info("Phase 3 complete.")
    return df_recon, df_r2


# ---------------------------------------------------------------------------
# Phase 4: Cross-Dataset Summary Statistics
# ---------------------------------------------------------------------------
def run_phase4(out_dir: Path, phase1_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Element-wise logFC stats, sparsity, gene-gene correlation."""
    log.info("=" * 60)
    log.info("PHASE 4: Cross-Dataset Summary Statistics")
    log.info("=" * 60)

    rows = []

    for short_name, ds_name in DATASETS.items():
        log.info("--- %s ---", short_name)
        mat, _, _ = load_logfc_matrix(ds_name)
        n_pert, n_genes = mat.shape

        flat = mat.ravel()
        row = {
            "dataset": short_name,
            "n_perturbations": n_pert,
            "n_genes": n_genes,
            "mean_logfc": float(np.mean(flat)),
            "std_logfc": float(np.std(flat)),
            "skewness_logfc": float(sp_stats.skew(flat)),
            "kurtosis_logfc": float(sp_stats.kurtosis(flat, fisher=True)),
            "sparsity_pct": float(np.mean(np.abs(flat) < 0.01) * 100),
        }

        # Gene-gene correlation (subsample 500 genes)
        rng = np.random.RandomState(RANDOM_STATE)
        n_sub = min(500, n_genes)
        gene_idx = rng.choice(n_genes, n_sub, replace=False)
        sub_mat = mat[:, gene_idx]
        corr = np.corrcoef(sub_mat.T)
        # Mean absolute off-diagonal
        mask = ~np.eye(n_sub, dtype=bool)
        row["mean_abs_gene_corr"] = float(np.mean(np.abs(corr[mask])))

        rows.append(row)
        log.info(
            "  std=%.4f, sparsity=%.1f%%, mean_abs_corr=%.4f",
            row["std_logfc"],
            row["sparsity_pct"],
            row["mean_abs_gene_corr"],
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "phase4_logfc_stats.tsv", sep="\t", index=False)
    log.info("Saved phase4_logfc_stats.tsv")

    log.info("Phase 4 complete.")
    return df


# ---------------------------------------------------------------------------
# Research document generation
# ---------------------------------------------------------------------------
def write_research_doc(out_dir: Path) -> None:
    """Read all TSV outputs and produce an interpretive summary."""
    log.info("Writing RESEARCH_K562_DIAGNOSTIC.md ...")

    sections = []
    sections.append("# K562 NMF+ICA Failure Mode Diagnostic\n")
    sections.append("## Overview\n")
    sections.append(
        "This document summarizes the diagnostic analysis comparing K562's "
        "perturbation response structure to HepG2, RPE1, and Jurkat. "
        "The goal is to understand why NMF+ICA decomposition helps the other "
        "three datasets but completely fails on K562.\n"
    )

    # Phase 1
    p1_path = out_dir / "phase1_spectrum_metrics.tsv"
    if p1_path.exists():
        df1 = pd.read_csv(p1_path, sep="\t")
        sections.append("## Phase 1: Spectral Characterization\n")
        sections.append("### Effective Rank\n")
        sections.append(
            df1[
                [
                    "dataset",
                    "n_perturbations",
                    "n_genes",
                    "rank_50",
                    "rank_80",
                    "rank_90",
                    "rank_95",
                    "rank_99",
                ]
            ].to_markdown(index=False)
        )
        sections.append("\n")

        k562 = df1[df1["dataset"] == "K562"].iloc[0]
        others = df1[df1["dataset"] != "K562"]
        mean_rank90_others = others["rank_90"].mean()
        ratio = k562["rank_90"] / mean_rank90_others if mean_rank90_others > 0 else 0

        sections.append(
            f"**K562 rank_90 = {int(k562['rank_90'])}** vs "
            f"others mean = {mean_rank90_others:.1f} "
            f"(ratio = {ratio:.2f}x)\n"
        )
        if ratio > 2.0:
            sections.append(
                "> **Finding**: K562 has >2x higher effective dimensionality. "
                "This is a primary explanation: the signal is spread across too many "
                "components for a rank-128 decomposition to rearrange usefully.\n"
            )

        sections.append("### Spectral Decay & Kurtosis\n")
        sections.append(
            df1[
                [
                    "dataset",
                    "spectral_decay_rate",
                    "condition_number",
                    "median_kurtosis",
                    "mean_kurtosis",
                    "pct_supergaussian",
                ]
            ].to_markdown(index=False)
        )
        sections.append("\n")

        if k562["median_kurtosis"] < 0.5 and others["median_kurtosis"].mean() > 1.0:
            sections.append(
                "> **Finding**: K562 PC scores are near-Gaussian (low kurtosis), "
                "making ICA degenerate to PCA — no independent source structure to exploit.\n"
            )

        sections.append("### NMF Shift Pathology\n")
        sections.append(
            df1[["dataset", "nmf_shift_l2", "nmf_shift_cond"]].to_markdown(index=False)
        )
        sections.append("\n")

        sections.append("![Eigenvalue Spectrum](phase1_eigenvalue_spectrum.png)\n")
        sections.append("![Cumulative Variance](phase1_cumvar.png)\n")
        sections.append("![Kurtosis Distribution](phase1_kurtosis_distribution.png)\n")

    # Phase 2
    p2_path = out_dir / "phase2_signal_capture.tsv"
    if p2_path.exists():
        df2 = pd.read_csv(p2_path, sep="\t")
        sections.append("## Phase 2: DE Gene Signal Capture\n")
        pivot = df2.pivot(index="k", columns="dataset", values="mean_signal_capture")
        sections.append(pivot.to_markdown())
        sections.append("\n")

        # Compare K562 at k=128 to others
        k128 = df2[df2["k"] == 128]
        k562_cap = k128[k128["dataset"] == "K562"]["mean_signal_capture"].values
        others_cap = k128[k128["dataset"] != "K562"]["mean_signal_capture"].values
        if len(k562_cap) > 0 and len(others_cap) > 0:
            sections.append(
                f"At k=128: K562 signal capture = {k562_cap[0]:.4f}, "
                f"others mean = {others_cap.mean():.4f}\n"
            )

        sections.append("![Signal Capture](phase2_signal_capture.png)\n")
        sections.append("![Effect Size](phase2_effect_size_distribution.png)\n")

    # Phase 3
    p3_path = out_dir / "phase3_reconstruction.tsv"
    if p3_path.exists():
        df3 = pd.read_csv(p3_path, sep="\t")
        sections.append("## Phase 3: ICA/NMF Decomposition Quality\n")
        sections.append("### Reconstruction MSE\n")
        sections.append(df3.to_markdown(index=False))
        sections.append("\n")

        k562_r = df3[df3["dataset"] == "K562"].iloc[0]
        ica_vs_pca = (
            k562_r["ica_mse"] / k562_r["pca_mse"] if k562_r["pca_mse"] > 0 else 0
        )
        sections.append(
            f"K562 ICA/PCA MSE ratio = {ica_vs_pca:.4f} "
            f"(1.0 means ICA adds nothing over PCA)\n"
        )

        sections.append("![Component Variance](phase3_component_r2.png)\n")

    # Phase 4
    p4_path = out_dir / "phase4_logfc_stats.tsv"
    if p4_path.exists():
        df4 = pd.read_csv(p4_path, sep="\t")
        sections.append("## Phase 4: Cross-Dataset Summary\n")
        sections.append(df4.to_markdown(index=False))
        sections.append("\n")

    # Conclusions
    sections.append("## Conclusions\n")
    sections.append(
        "The analysis tests 4 hypotheses for why NMF+ICA fails on K562:\n\n"
        "1. **Flat spectrum** — K562 has higher effective dimensionality, "
        "making truncated decomposition rearrangements unhelpful\n"
        "2. **Weak effects** — K562 perturbation effects have lower SNR\n"
        "3. **Gaussian components** — K562 PC scores are near-Gaussian, "
        "so ICA ≈ PCA\n"
        "4. **NMF shift pathology** — Non-negativity shift distorts K562 "
        "more than others\n\n"
        "See per-phase findings above for which hypotheses are supported by the data.\n"
    )

    doc = "\n".join(sections)
    (out_dir / "RESEARCH_K562_DIAGNOSTIC.md").write_text(doc, encoding="utf-8")
    log.info("Saved RESEARCH_K562_DIAGNOSTIC.md")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="K562 failure mode diagnostic for NMF+ICA pipeline"
    )
    parser.add_argument(
        "--phase",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Which phase to run (default: all)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/k562_diagnostic",
        help="Output directory for results",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("Output directory: %s", out_dir.resolve())

    phases = [args.phase] if args.phase != "all" else ["1", "2", "3", "4"]

    phase1_df = None
    for phase in phases:
        if phase == "1":
            phase1_df = run_phase1(out_dir)
        elif phase == "2":
            run_phase2(out_dir)
        elif phase == "3":
            run_phase3(out_dir)
        elif phase == "4":
            run_phase4(out_dir, phase1_df)

    # Write research doc if all phases ran or phase 4 just finished
    if args.phase == "all" or args.phase == "4":
        write_research_doc(out_dir)

    log.info("Done.")


if __name__ == "__main__":
    main()
