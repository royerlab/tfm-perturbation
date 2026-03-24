"""Compute RSA (Mantel) and CKA between gene-expression logFC and various embeddings.

Outputs a JSON summary and per-embedding CSVs to the output directory.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ZARR_PATH = Path("/hpc/projects/icd.fast.ops/multpert/cellxstate/adata_cropseq.zarr")
OTHER_EMB_DIR = Path("/hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings")
PERTURBSEQ_DIR = Path("/hpc/projects/icd.fast.ops/multpert/presage/cache/perturbseq_pseudobulk")
CELLXSTATE_DIR = Path("/hpc/projects/icd.fast.ops/multpert/cellxstate")
OUTPUT_DIR = Path("/hpc/projects/icd.fast.ops/multpert/representation_analysis")

PERTURB_COL = "perturbation"
BATCH_COL = "Batch"
CONTROL_KEY = "NTC"

# Embedding files to analyse.
# key = human-readable name, value = path to pickle
EMBEDDING_SOURCES: dict[str, Path] = {
    # --- other_embeddings directory (gene-level) ---
    "GenePT_ada": OTHER_EMB_DIR / "GenePT_ada.pkl",
    "GenePT_protein": OTHER_EMB_DIR / "GenePT_protein_embedding.pkl",
    "ESM": OTHER_EMB_DIR / "esm_emb_gene2esm.pkl",
    "BioGPT": OTHER_EMB_DIR / "biogpt_emb_gene2biogpt.pkl",
    "A549_CP186": OTHER_EMB_DIR / "A549_CP186.pkl",
    "HeLa_DMEM": OTHER_EMB_DIR / "HeLa_DMEM.pkl",
    "HeLa_HPLM": OTHER_EMB_DIR / "HeLa_HPLM.pkl",
    "CRISPRGeneEffect_DepMap": OTHER_EMB_DIR / "CRISPRGeneEffectDepMap.pkl",
    "CRISPRScreen_DepMap_PCA128": OTHER_EMB_DIR / "CRISPRScreenDepMap_PCA128.pkl",
    "CRISPRScreen_BioGrid": OTHER_EMB_DIR / "CRISPRScreenBioGrid.pkl",
    "CRISPRScreen_Combined": OTHER_EMB_DIR / "CRISPRScreenCombined.pkl",
    "DepMap_table": OTHER_EMB_DIR / "depmap_table_processed.pkl",
    "BioGrid_table": OTHER_EMB_DIR / "biogrid_table_processed.pkl",
    "Funk_CellProfiler": OTHER_EMB_DIR / "funk.cellprofiler.embeddings.pkl",
    # --- other_embeddings (pseudobulk vision, perturbation-level) ---
    "CellProfiler_phase": OTHER_EMB_DIR / "cellxstate_pseudobulk_cellprofiler_phase.pkl",
    "DINOv3_allmarkers": OTHER_EMB_DIR / "cellxstate_pseudobulk_dinov3_allmarkers.pkl",
    "DINOv3_phase": OTHER_EMB_DIR / "cellxstate_pseudobulk_dinov3_phase.pkl",
    # --- cellxstate directory pickles (vision pseudobulk, may duplicate above) ---
    "cellxstate_CP_phase": CELLXSTATE_DIR / "pseudobulk_cellprofiler_phase.pkl",
    "cellxstate_DINOv3_allmarkers": CELLXSTATE_DIR / "pseudobulk_dinov3_allmarkers.pkl",
    "cellxstate_DINOv3_phase": CELLXSTATE_DIR / "pseudobulk_dinov3_phase.pkl",
    # --- perturbseq pseudobulk logFC from other datasets/cell lines ---
    "perturbseq_cellxstate": PERTURBSEQ_DIR / "cellxstate_pseudobulk.pkl",
    "perturbseq_nadig_hepg2": PERTURBSEQ_DIR / "nadig_hepg2_pseudobulk.pkl",
    "perturbseq_nadig_jurkat": PERTURBSEQ_DIR / "nadig_jurkat_pseudobulk.pkl",
    "perturbseq_replogle_k562_essential": PERTURBSEQ_DIR / "replogle_k562_essential_unfiltered_pseudobulk.pkl",
    "perturbseq_replogle_k562_gw": PERTURBSEQ_DIR / "replogle_k562_gw_pseudobulk.pkl",
    "perturbseq_replogle_rpe1_essential": PERTURBSEQ_DIR / "replogle_rpe1_essential_unfiltered_pseudobulk.pkl",
    # --- proteinxlocation embeddings ---
    "proteinxlocation_hein2025_hek293": OTHER_EMB_DIR / "proteinxlocation_hein2025_hek293.pkl",
}


# ---------------------------------------------------------------------------
# Batch-aware logFC pseudobulk (mirrors presage.py implementation)
# ---------------------------------------------------------------------------
def compute_batch_aware_logfc(
    adata: ad.AnnData,
    perturb_field: str,
    batch_field: str,
    control_key: str,
) -> pd.DataFrame:
    """Return a DataFrame (perturbations x genes) of batch-corrected logFC."""
    log.info("Aggregating pseudobulk by (%s, %s)...", perturb_field, batch_field)
    pseudobulk = sc.get.aggregate(
        adata, by=[perturb_field, batch_field], func=["sum", "count_nonzero"]
    )
    if "sum" in pseudobulk.layers:
        pseudobulk.X = _to_dense(pseudobulk.layers["sum"])
    if pseudobulk.X.max() > 1000:
        sc.pp.normalize_total(pseudobulk, inplace=True)
        sc.pp.log1p(pseudobulk)

    pert_mask = pseudobulk.obs[perturb_field].astype(str) != control_key
    ctrl_mask = pseudobulk.obs[perturb_field].astype(str) == control_key
    pert_pb = pseudobulk[pert_mask].copy()
    ctrl_pb = pseudobulk[ctrl_mask].copy()

    log.info("Subtracting batch-matched controls...")
    for batch in pert_pb.obs[batch_field].astype(str).unique():
        bmask = (pert_pb.obs[batch_field].astype(str) == batch).to_numpy()
        ctrl_batch = ctrl_pb[ctrl_pb.obs[batch_field].astype(str) == batch]
        if ctrl_batch.n_obs == 0:
            log.warning("No control for batch %s, skipping.", batch)
            continue
        pert_pb.X[bmask] = _to_dense(pert_pb.X[bmask]) - _to_dense(ctrl_batch.X)

    log.info("Averaging across batches per perturbation...")
    agg = sc.get.aggregate(pert_pb, by=[perturb_field], func=["mean"])
    if "mean" in agg.layers:
        agg.X = _to_dense(agg.layers["mean"])

    labels = agg.obs[perturb_field].astype(str).values
    X = _to_dense(agg.X).astype(np.float32)
    return pd.DataFrame(X, index=labels, columns=adata.var_names.tolist())


def _to_dense(x: np.ndarray) -> np.ndarray:
    if hasattr(x, "toarray"):
        return np.asarray(x.toarray(), dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


# ---------------------------------------------------------------------------
# RSA / Mantel test
# ---------------------------------------------------------------------------
def _fast_pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation without scipy overhead."""
    xm = x - x.mean()
    ym = y - y.mean()
    return float(np.dot(xm, ym) / (np.sqrt(np.dot(xm, xm) * np.dot(ym, ym)) + 1e-30))


def mantel_test(
    sim_a: np.ndarray,
    sim_b: np.ndarray,
    n_permutations: int = 10_000,
    seed: int = 42,
) -> dict:
    """Mantel test between two similarity matrices.

    Uses Pearson on raw values and Spearman (Pearson on ranks) for the
    permutation test.  Vectorised inner loop avoids scipy call overhead.
    """
    n = sim_a.shape[0]
    triu_i, triu_j = np.triu_indices(n, k=1)

    ua = sim_a[triu_i, triu_j].astype(np.float64)
    ub = sim_b[triu_i, triu_j].astype(np.float64)

    # Observed statistics
    r_obs = _fast_pearson(ua, ub)
    rho_obs, _ = spearmanr(ua, ub)

    # Pre-centre ub for fast Pearson in permutation loop
    ub_c = ub - ub.mean()
    ub_ss = np.dot(ub_c, ub_c)

    # Use flat indexing for speed
    sim_a_flat = sim_a.ravel()

    rng = np.random.default_rng(seed)
    r_perm_count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(n)
        flat_idx = perm[triu_i] * n + perm[triu_j]
        ua_p = sim_a_flat[flat_idx]
        ua_p_c = ua_p - ua_p.mean()
        r_p = np.dot(ua_p_c, ub_c) / (np.sqrt(np.dot(ua_p_c, ua_p_c) * ub_ss) + 1e-30)
        if r_p >= r_obs:
            r_perm_count += 1

    return {
        "mantel_pearson_r": float(r_obs),
        "mantel_pearson_pvalue": (r_perm_count + 1) / (n_permutations + 1),
        "mantel_spearman_rho": float(rho_obs),
    }


# ---------------------------------------------------------------------------
# CKA (linear)
# ---------------------------------------------------------------------------
def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Compute linear Centered Kernel Alignment between two matrices (n x p1, n x p2)."""
    # Center columns
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)

    # HSIC with linear kernels: trace(X X^T Y Y^T) after centering
    # Efficient formulation: ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    YtX = Y.T @ X
    XtX = X.T @ X
    YtY = Y.T @ Y

    hsic_xy = np.sum(YtX ** 2)
    hsic_xx = np.sum(XtX ** 2)
    hsic_yy = np.sum(YtY ** 2)

    if hsic_xx == 0 or hsic_yy == 0:
        return 0.0
    return float(hsic_xy / np.sqrt(hsic_xx * hsic_yy))


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def load_embedding(path: Path) -> pd.DataFrame:
    """Load a pickle embedding, returning a DataFrame with string index."""
    df = pd.read_pickle(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected DataFrame at {path}, got {type(df)}")
    df.index = df.index.astype(str)
    return df


def run_analysis() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Compute batch-aware logFC
    logfc_cache = OUTPUT_DIR / "logfc_pseudobulk.pkl"
    if logfc_cache.exists():
        log.info("Loading cached logFC from %s", logfc_cache)
        logfc_df = pd.read_pickle(logfc_cache)
    else:
        log.info("Loading adata from %s ...", ZARR_PATH)
        adata = ad.read_zarr(ZARR_PATH)
        log.info("Computing batch-aware logFC pseudobulk...")
        logfc_df = compute_batch_aware_logfc(adata, PERTURB_COL, BATCH_COL, CONTROL_KEY)
        logfc_df.to_pickle(logfc_cache)
        log.info("Saved logFC cache to %s", logfc_cache)

    ref_perturbations = set(logfc_df.index.tolist())
    log.info("Reference logFC: %d perturbations, %d genes", len(ref_perturbations), logfc_df.shape[1])

    # 2. Reference cosine similarity matrix
    logfc_sim = cosine_similarity(logfc_df.values)
    ref_labels = logfc_df.index.tolist()

    results = []

    for name, path in EMBEDDING_SOURCES.items():
        log.info("--- Processing %s ---", name)
        if not path.exists():
            log.warning("File not found: %s, skipping.", path)
            continue

        try:
            emb_df = load_embedding(path)
        except Exception as e:
            log.warning("Failed to load %s: %s", name, e)
            continue

        # Find overlapping perturbations
        emb_perturbations = set(emb_df.index.tolist())
        overlap = sorted(ref_perturbations & emb_perturbations)

        if len(overlap) < 10:
            log.warning(
                "%s: only %d overlapping perturbations (need >=10), skipping.",
                name, len(overlap),
            )
            results.append({
                "embedding": name,
                "n_overlap": len(overlap),
                "n_ref": len(ref_perturbations),
                "n_emb": len(emb_perturbations),
                "emb_dim": emb_df.shape[1],
                "skipped": True,
                "reason": "insufficient overlap",
            })
            continue

        log.info(
            "%s: %d overlapping perturbations (ref=%d, emb=%d, dim=%d)",
            name, len(overlap), len(ref_perturbations), len(emb_perturbations), emb_df.shape[1],
        )

        # Subset both to overlap
        logfc_sub = logfc_df.loc[overlap].values.astype(np.float32)
        emb_sub = emb_df.loc[overlap].values.astype(np.float32)

        # Handle NaN/Inf
        logfc_sub = np.nan_to_num(logfc_sub, nan=0.0, posinf=0.0, neginf=0.0)
        emb_sub = np.nan_to_num(emb_sub, nan=0.0, posinf=0.0, neginf=0.0)

        # Cosine similarity matrices
        sim_logfc = cosine_similarity(logfc_sub)
        sim_emb = cosine_similarity(emb_sub)

        # RSA / Mantel test
        log.info("  Running Mantel test (10k permutations)...")
        mantel_res = mantel_test(sim_logfc, sim_emb)

        # CKA
        log.info("  Computing linear CKA...")
        cka_val = linear_cka(logfc_sub, emb_sub)

        entry = {
            "embedding": name,
            "n_overlap": len(overlap),
            "n_ref": len(ref_perturbations),
            "n_emb": len(emb_perturbations),
            "emb_dim": emb_df.shape[1],
            "skipped": False,
            "linear_cka": float(cka_val),
            **mantel_res,
        }
        results.append(entry)
        log.info(
            "  -> CKA=%.4f, Mantel r=%.4f (p=%.4f), Mantel rho=%.4f",
            cka_val,
            mantel_res["mantel_pearson_r"],
            mantel_res["mantel_pearson_pvalue"],
            mantel_res["mantel_spearman_rho"],
        )

    # 3. Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "rsa_cka_results.csv", index=False)
    with open(OUTPUT_DIR / "rsa_cka_results.json", "w") as f:
        json.dump(results, f, indent=2)

    log.info("Results saved to %s", OUTPUT_DIR)
    log.info("\n%s", results_df.to_string(index=False))


if __name__ == "__main__":
    run_analysis()
