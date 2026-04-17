#!/usr/bin/env python3
"""Parse TabICL OTMatch autoresearch results from SLURM output directories."""

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RESULTS_ROOT = Path(
    "/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/tabicl_cellmatch_autoresearch"
)
BASELINE_ROOT = Path(
    "/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems_hvg"
)
DRUG_SPLITS = Path(__file__).parent / "drug_splits.json"
OUT_DIR = Path(__file__).parent

TARGET_CELL_TYPES = ["NK cells", "B cells", "Myeloid cells"]
DONORS = ["Donor_1", "Donor_2", "Donor_3"]

# Default param values (to show only non-defaults in key_params)
DEFAULTS = {
    "ot_max_size": "2000",
    "n_pca": "100",
    "ot_cost_metric": "sqeuclidean",
    "ot_cost_scale": "false",
    "ot_solver": "emd",
    "ot_reg": "0.1",
    "match_n_pca": "null",
    "pca_whiten": "false",
    "scale_y": "false",
    "n_estimators": "8",
}

PARAM_KEYS = list(DEFAULTS.keys())


def load_drug_splits() -> list[dict[str, list[str]]]:
    """Load drug split folds."""
    with open(DRUG_SPLITS) as f:
        data = json.load(f)
    return data["folds"]


def extract_donor_from_path(path: str) -> str | None:
    """Extract donor name from a file path."""
    m = re.search(r"(Donor_\d+)", path)
    return m.group(1) if m else None


def extract_params_from_config(config: dict) -> dict[str, str]:
    """Extract model params from resolved Hydra config."""
    model = config.get("model", {})
    params: dict[str, str] = {}
    for key in PARAM_KEYS:
        if key == "n_estimators":
            val = model.get("tabicl_regressor", {}).get(key)
        else:
            val = model.get(key)
        if val is not None:
            params[key] = str(val).lower() if isinstance(val, bool) else str(val)
    return params


def load_results_pkl(pkl_path: Path) -> dict | None:
    """Load cellmatch_results.pkl."""
    try:
        with open(pkl_path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def compute_split_metrics(
    results: dict,
    folds: list[dict[str, list[str]]],
) -> dict[str, dict[str, float]]:
    """Compute per-fold, per-cell-type drug-split metrics.

    Returns dict with keys like 'fold0_NK cells' -> {val_r2, val_pearson, test_r2, ...}
    """
    out = {}
    for fold_idx, fold in enumerate(folds):
        val_drugs = set(fold["val"])
        test_drugs = set(fold["test"])

        for ct, ct_data in results.items():
            r2_dict = ct_data.get("per_drug_r2", {})
            pearson_dict = ct_data.get("per_drug_pearson", {})

            val_r2s = [r2_dict[d] for d in val_drugs if d in r2_dict]
            val_ps = [pearson_dict[d] for d in val_drugs if d in pearson_dict]
            test_r2s = [r2_dict[d] for d in test_drugs if d in r2_dict]
            test_ps = [pearson_dict[d] for d in test_drugs if d in pearson_dict]

            key = f"fold{fold_idx}_{ct}"
            out[key] = {
                "val_r2": float(np.mean(val_r2s)) if val_r2s else float("nan"),
                "val_pearson": float(np.mean(val_ps)) if val_ps else float("nan"),
                "test_r2": float(np.mean(test_r2s)) if test_r2s else float("nan"),
                "test_pearson": float(np.mean(test_ps)) if test_ps else float("nan"),
                "n_val": len(val_r2s),
                "n_test": len(test_r2s),
            }
    return out


def _resolve_output_dir(sweep_subdir: Path) -> Path | None:
    """Extract the config,<hash> output dir from train.log in sweep subdir."""
    log_path = sweep_subdir / "train.log"
    if not log_path.exists():
        return None
    for line in log_path.read_text(errors="ignore").splitlines():
        if "Output directory:" in line:
            m = re.search(r"Output directory:\s*(.+)", line)
            if m:
                return Path(m.group(1).strip())
    return None


def find_autoresearch_runs() -> list[dict]:
    """Find all runs via Hydra sweep subdirs (.hydra/config.yaml + train.log)."""
    rows = []
    if not RESULTS_ROOT.exists():
        return rows

    folds = load_drug_splits()
    seen_pkl_dirs: set[str] = set()

    for config_path in sorted(RESULTS_ROOT.rglob(".hydra/config.yaml")):
        sweep_subdir = config_path.parent.parent

        with open(config_path) as f:
            config = yaml.safe_load(f) or {}

        model = config.get("model", {})
        donor = extract_donor_from_path(model.get("data_file_path", ""))
        params = extract_params_from_config(config)

        # Resolve output dir from train.log
        output_dir = _resolve_output_dir(sweep_subdir)
        if output_dir is None:
            output_dir = sweep_subdir  # fallback

        pkl_path = output_dir / "cellmatch_results.pkl"
        if not pkl_path.exists():
            continue

        pkl_dir = str(pkl_path.parent)
        if pkl_dir in seen_pkl_dirs:
            continue
        seen_pkl_dirs.add(pkl_dir)

        results = load_results_pkl(pkl_path)
        if results is None:
            continue

        split_metrics = compute_split_metrics(results, folds)
        for detail_key, metrics in split_metrics.items():
            fold_str, ct = detail_key.split("_", 1)
            rows.append({
                "donor": donor,
                "cell_type": ct,
                "fold": fold_str,
                "source": "autoresearch",
                "run_dir": pkl_dir,
                **params,
                **metrics,
            })

    return rows


def find_baseline_runs() -> list[dict]:
    """Find baseline runs (tabicl_hvg_pca100_Donor_{1,2,3})."""
    rows = []
    folds = load_drug_splits()

    for donor in DONORS:
        baseline_dir = BASELINE_ROOT / f"tabicl_hvg_pca100_{donor}"
        pkl_path = baseline_dir / "cellmatch_results.pkl"
        if not pkl_path.exists():
            continue

        results = load_results_pkl(pkl_path)
        if results is None:
            continue

        # Baseline params (known from original run)
        params = {"ot_max_size": "2000", "n_pca": "100"}

        split_metrics = compute_split_metrics(results, folds)
        for detail_key, metrics in split_metrics.items():
            fold_str, ct = detail_key.split("_", 1)
            rows.append({
                "donor": donor,
                "cell_type": ct,
                "fold": fold_str,
                "source": "baseline",
                "run_dir": str(baseline_dir),
                **params,
                **metrics,
            })

    return rows


def build_key_params(params: dict) -> str:
    """Build a human-readable key_params string showing non-default values."""
    parts = []
    for k in PARAM_KEYS:
        val = str(params.get(k, DEFAULTS[k]))
        if val in ("nan", "None", ""):
            continue
        if val != DEFAULTS[k]:
            parts.append(f"{k}={val}")
    return ", ".join(parts) if parts else "defaults"


def aggregate(detail_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate detail rows into one row per experiment config."""
    # Group by params (source + non-metric columns)
    group_cols = [c for c in PARAM_KEYS if c in detail_df.columns]
    group_cols = ["source"] + group_cols

    agg_rows = []
    for keys, grp in detail_df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        params = dict(zip(group_cols, keys))

        val_r2 = grp["val_r2"].mean()
        val_pearson = grp["val_pearson"].mean()
        test_r2 = grp["test_r2"].mean()
        test_pearson = grp["test_pearson"].mean()
        n_runs = grp["run_dir"].nunique()

        status = "keep" if val_r2 > -1.0 else "crash"

        agg_rows.append({
            "key_params": build_key_params(params),
            "val_r2": round(val_r2, 6),
            "val_pearson": round(val_pearson, 6),
            "test_r2": round(test_r2, 6),
            "test_pearson": round(test_pearson, 6),
            "n_runs": n_runs,
            "status": status,
            "source": params.get("source", ""),
            **{k: params.get(k, DEFAULTS[k]) for k in PARAM_KEYS},
        })

    agg_df = pd.DataFrame(agg_rows)
    agg_df = agg_df.sort_values("val_r2", ascending=False).reset_index(drop=True)
    agg_df.insert(0, "exp_id", range(len(agg_df)))
    return agg_df


def main():
    detail_rows = find_baseline_runs() + find_autoresearch_runs()
    if not detail_rows:
        print("No results found yet. Check SLURM job status.")
        sys.exit(0)

    detail_df = pd.DataFrame(detail_rows)

    # Save detail TSV
    detail_path = OUT_DIR / "otmatch_results_detail.tsv"
    detail_df.to_csv(detail_path, sep="\t", index=False)
    print(f"Wrote {len(detail_df)} detail rows to {detail_path}")

    # Aggregate
    agg_df = aggregate(detail_df)
    agg_path = OUT_DIR / "otmatch_results.tsv"
    agg_df.to_csv(agg_path, sep="\t", index=False)
    print(f"Wrote {len(agg_df)} aggregated configs to {agg_path}")

    # Summary
    good = agg_df[agg_df["status"] == "keep"]
    print(f"\n=== OTMatch Results Summary ===")
    print(f"Total configs: {len(agg_df)} ({len(good)} good)")

    if not good.empty:
        baseline = good[good["source"] == "baseline"]
        if not baseline.empty:
            bl_val = baseline.iloc[0]["val_r2"]
            bl_pearson = baseline.iloc[0]["val_pearson"]
            print(f"Baseline: val_r2={bl_val:.4f}, val_pearson={bl_pearson:.4f}")
        else:
            bl_val = None

        print(f"\n{'Rank':<5} {'val_r2':<10} {'val_pear':<10} {'test_r2':<10} {'n_runs':<7} {'Source':<14} {'Params'}")
        print("-" * 110)
        for i, (_, row) in enumerate(good.head(20).iterrows()):
            delta = ""
            if bl_val is not None and row["source"] != "baseline":
                d = row["val_r2"] - bl_val
                delta = f" ({d:+.4f})"
            print(
                f"{i+1:<5} {row['val_r2']:<10.4f} {row['val_pearson']:<10.4f} "
                f"{row['test_r2']:<10.4f} {row['n_runs']:<7} "
                f"{row['source']:<14} {row['key_params']}{delta}"
            )


if __name__ == "__main__":
    main()
