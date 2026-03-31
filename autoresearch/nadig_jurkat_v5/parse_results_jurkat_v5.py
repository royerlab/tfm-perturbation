#!/usr/bin/env python3
"""Parse jurkat v5 autoresearch results from SLURM output directories."""

import json
import pickle
import sys
from pathlib import Path

import pandas as pd

RESULTS_BASE = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results")
V5_PREFIXES = ("tabicl_v5_", "tabicl_v5p2_", "tabicl_v5p3_")

# Batch descriptions for human-readable output
BATCH_DESCRIPTIONS = {
    "global_ypca": "A: Global Fusion + y_pca",
    "lasso_alpha": "B: Lasso + alpha",
    "ridge_alpha": "B: Ridge + alpha",
    "nest_global": "C: n_estimators + global",
    "nest_nofusion": "C: n_estimators (control)",
    "loo_no_dinov3": "D: LOO drop dinov3",
    "loo_no_funk": "D: LOO drop funk_cp",
    "loo_no_biogpt": "D: LOO drop biogpt",
    "loo_no_esm": "D: LOO drop esm",
    "loo_no_strmed": "D: LOO drop str_med",
    "loo_no_strhigh": "D: LOO drop str_high",
    "loo_no_crispr": "D: LOO drop crispr",
    "subset_pathway": "E: Pathway-only (3 mods)",
    "subset_functional": "E: Functional-only (2 mods)",
    "subset_prottext": "E: Protein+text (2 mods)",
    "subset_best3a": "E: Best-3 (str_h+crispr+bio)",
    "subset_best3b": "E: Best-3 (str_h+str_m+dino)",
    "subset_best5": "E: Best-5 (str_h+cri+bio+funk+esm)",
    "subset_topgenept": "E: Top+GenePT (9 mods)",
    "subset_pertcat": "E: Perturb catalogue (2 mods)",
    "subset_top_pertcat": "E: Top+PertCat (9 mods)",
    "subset_no_strmed": "E: All except str_med (6 mods)",
    "sg_global": "F: scale_genes + global",
    "sg_ridge": "F: scale_genes + ridge",
    "multiseed": "G: Multi-seed",
    "kitchen_global": "H: Kitchen global",
    "kitchen_global_v2": "H: Kitchen global v2",
    "kitchen_global_sg": "H: Kitchen global+sg",
    "kitchen_ridge": "H: Kitchen ridge",
    "lowxpca_global": "I: Low x_pca + global",
    "lowypca_global": "I: Very low y_pca + global",
    "lowboth_global": "I: Low x_pca + y_pca + global",
    # Phase 2
    "best3b_ypca": "J: Best-3b + y_pca",
    "best3b_xpca": "K: Best-3b + x_pca",
    "best3b_nest": "L: Best-3b + n_estimators",
    "best3b_lasso": "M: Best-3b + lasso",
    "best3b_ridge": "M: Best-3b + ridge",
    "best3b_kitchen": "N: Best-3b kitchen sink",
    "best3b_concat": "O: Best-3b + concat",
    "pathway_ypca": "P: Pathway + y_pca",
    "3mod_strfunk": "Q: 3-mod str+funk",
    "lasso_7mod": "R: Lasso 7-mod (rerun)",
    "ridge_7mod": "R: Ridge 7-mod (rerun)",
    "best3b_sg": "S: Best-3b + scale_genes",
    "best3b_varmod": "T: Best-3b + variance_mod",
    "best3b_seeds": "U: Best-3b multi-seed",
    "4mod_crispr": "V: 4-mod +crispr",
    "4mod_funk": "V: 4-mod +funk",
    "4mod_strhigh2": "V: 4-mod +str_high",
    "4mod_genept": "V: 4-mod +genept",
    # Phase 3
    "best3b_ridge_xpca": "W: Best-3b ridge+x_pca",
    "best3b_concat_xpca": "X: Best-3b concat+x_pca",
    "best3b_ridge_ypca": "Y: Best-3b ridge+y_pca",
    "best3b_ridge_kitchen": "Z: Best-3b ridge kitchen",
    "best3b_xval": "AA: Cross-split validation",
    "pathway_ridge": "AB: Pathway + ridge",
    "pathway_concat": "AC: Pathway + concat",
}


def parse_metrics_pair(run_dir: Path) -> dict | None:
    """Parse val and test metrics from a run directory."""
    val_path = run_dir / "tabicl_multiview_val_metrics.json"
    test_path = run_dir / "tabicl_multiview_test_metrics.json"

    result = {}
    for path, prefix in [(val_path, "val"), (test_path, "test")]:
        if not path.exists():
            continue
        try:
            with open(path) as f:
                data = json.load(f)
            summary = data.get("summary", {})
            mse = summary.get("paper_relative_mse_top20_de")
            cos = summary.get("paper_cosine_top20_de")
            if mse is not None:
                result[f"{prefix}_mse_top20"] = mse
            if cos is not None:
                result[f"{prefix}_cos_top20"] = cos
        except (json.JSONDecodeError, KeyError, FileNotFoundError):
            continue

    return result if result else None


def extract_params_from_artifact(run_dir: Path) -> dict[str, str]:
    """Extract model parameters from the artifact pickle."""
    artifact_path = run_dir.parent / "tabicl_multiview_artifact.pkl"
    params = {}
    if not artifact_path.exists():
        return params
    try:
        with open(artifact_path, "rb") as f:
            data = pickle.load(f)
        meta = data.get("metadata", {})
        param_keys = [
            "y_pca_n_components", "x_pca_n_components",
            "fusion_weighting_mode", "stacking_alpha",
            "scale_representation", "scale_genes",
            "x_decomposition", "y_decomposition",
            "concat_modality_features",
        ]
        for k in param_keys:
            if k in meta:
                params[k] = str(meta[k])
        # Extract modality names
        modalities = data.get("modalities", {})
        if modalities:
            params["n_modalities"] = str(len(modalities))
            params["modalities"] = ",".join(sorted(modalities.keys()))
        # Extract regressor params from metadata
        for k in ["n_estimators", "norm_methods", "feat_shuffle_method", "outlier_threshold"]:
            if k in meta:
                params[k] = str(meta[k])
    except Exception:
        pass
    return params


def find_all_results() -> list[dict]:
    """Find all v5 jurkat results across SLURM output directories."""
    rows = []
    exp_id = 0

    v5_projects = sorted(
        p for p in RESULTS_BASE.iterdir()
        if any(p.name.startswith(pfx) for pfx in V5_PREFIXES) and "jurkat" in p.name
    )

    for project_dir in v5_projects:
        project_name = project_dir.name
        exp_type = project_name
        for pfx in V5_PREFIXES:
            exp_type = exp_type.replace(pfx, "")
        exp_type = exp_type.replace("_jurkat", "")
        batch_desc = BATCH_DESCRIPTIONS.get(exp_type, exp_type)

        # Walk ALL subdirs looking for metrics files
        # Structure: project/config_hash/logs/ or project/date/time/logs/
        for run_dir in sorted(project_dir.rglob("logs")):
            if not run_dir.is_dir():
                continue
            val_path = run_dir / "tabicl_multiview_val_metrics.json"
            if not val_path.exists():
                continue

            metrics = parse_metrics_pair(run_dir)
            if metrics is None:
                continue

            params = extract_params_from_artifact(run_dir)
            val_mse = metrics.get("val_mse_top20")
            status = "keep"
            if val_mse is not None and val_mse > 2.0:
                status = "crash"

            # Build key params string from artifact metadata
            key_parts = []
            for k in [
                "fusion_weighting_mode", "y_pca_n_components",
                "x_pca_n_components", "stacking_alpha",
                "n_estimators", "scale_genes",
                "n_modalities",
            ]:
                if k in params:
                    # Only show non-default values
                    defaults = {
                        "fusion_weighting_mode": "none",
                        "y_pca_n_components": "128",
                        "x_pca_n_components": "128",
                        "scale_genes": "False",
                        "n_modalities": "7",
                    }
                    if params[k] != defaults.get(k, ""):
                        short = k.replace("_n_components", "").replace("_weighting_mode", "")
                        key_parts.append(f"{short}={params[k]}")

            rows.append(
                {
                    "exp_id": exp_id,
                    "batch": batch_desc,
                    "exp_type": exp_type,
                    "val_mse_top20": val_mse,
                    "val_cos_top20": metrics.get("val_cos_top20"),
                    "test_mse_top20": metrics.get("test_mse_top20"),
                    "test_cos_top20": metrics.get("test_cos_top20"),
                    "status": status,
                    "key_params": ", ".join(key_parts),
                    "run_dir": str(run_dir),
                }
            )
            exp_id += 1

    return rows


def main():
    rows = find_all_results()
    if not rows:
        print("No results found yet. Check SLURM job status.")
        sys.exit(0)

    df = pd.DataFrame(rows)
    df = df.sort_values("val_mse_top20")

    output_path = Path(__file__).parent / "jurkat_v5_results.tsv"
    df.to_csv(output_path, sep="\t", index=False)
    print(f"Wrote {len(df)} results to {output_path}")

    # Print summary
    good = df[df["status"] == "keep"]
    bad = df[df["status"] == "crash"]
    print(f"\n=== Jurkat v5 Results Summary ===")
    print(f"Total: {len(df)} experiments ({len(good)} good, {len(bad)} crashed)")

    BASELINE = 0.7629
    V4_BEST = 0.7423

    if not good.empty:
        best = good.iloc[0]
        best_val = best["val_mse_top20"]
        pct_vs_base = (best_val - BASELINE) / BASELINE * 100
        pct_vs_v4 = (best_val - V4_BEST) / V4_BEST * 100
        print(f"\nBest val MSE: {best_val:.6f}")
        print(f"  vs baseline (0.7629): {pct_vs_base:+.2f}%")
        print(f"  vs v4 best  (0.7423): {pct_vs_v4:+.2f}%")
        print(f"  Batch: {best['batch']}")
        print(f"  Params: {best['key_params']}")
        if best["test_mse_top20"] is not None:
            print(f"  Test MSE: {best['test_mse_top20']:.6f}")

    print(f"\n--- Top 20 Results ---")
    print(f"{'Rank':<5} {'Val MSE':<10} {'Test MSE':<10} {'vs Base':<9} {'vs v4':<9} {'Batch':<35} {'Params'}")
    print("-" * 140)
    for i, (_, row) in enumerate(good.head(20).iterrows()):
        val = row["val_mse_top20"]
        test = row["test_mse_top20"]
        pct_b = (val - BASELINE) / BASELINE * 100
        pct_v4 = (val - V4_BEST) / V4_BEST * 100
        test_str = f"{test:.6f}" if test is not None else "N/A"
        print(
            f"{i+1:<5} {val:<10.6f} {test_str:<10} {pct_b:+.2f}%   {pct_v4:+.2f}%   "
            f"{row['batch']:<35} {row['key_params']}"
        )

    # Per-batch summary
    print(f"\n--- Per-Batch Summary ---")
    for batch in sorted(good["batch"].unique()):
        batch_df = good[good["batch"] == batch]
        best_row = batch_df.iloc[0]
        val = best_row["val_mse_top20"]
        pct_b = (val - BASELINE) / BASELINE * 100
        print(
            f"  {batch:<38} best={val:.6f} ({pct_b:+.2f}%), "
            f"n={len(batch_df)}, params=[{best_row['key_params']}]"
        )

    # LOO analysis
    loo_df = good[good["exp_type"].str.startswith("loo_")]
    if not loo_df.empty:
        print(f"\n--- Leave-One-Out Analysis (vs v4 global=0.7423) ---")
        for _, row in loo_df.sort_values("val_mse_top20").iterrows():
            val = row["val_mse_top20"]
            delta = (val - V4_BEST) / V4_BEST * 100
            dropped = row["exp_type"].replace("loo_no_", "")
            verdict = "HELPS (drop hurts)" if val > V4_BEST else "HURTS (drop helps)"
            print(f"  Drop {dropped:<12} val={val:.6f} ({delta:+.2f}%)  {verdict}")


if __name__ == "__main__":
    main()
