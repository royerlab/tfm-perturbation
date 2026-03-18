#!/usr/bin/env python3
"""Parse v4 autoresearch results from SLURM output directories."""

import json
import sys
from pathlib import Path

import pandas as pd

RESULTS_BASE = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results")
V4_PROJECTS = [p for p in RESULTS_BASE.iterdir() if p.name.startswith("tabicl_v4_")]

# Map config name to short dataset name
DATASET_MAP = {
    "tabicl_multiview_nadig_hepg2": "hepg2",
    "tabicl_multiview_nadig_jurkat": "jurkat",
    "tabicl_multiview_replogle_k562_essential_unfiltered": "k562",
    "tabicl_multiview_replogle_k562_gw": "k562_gw",
    "tabicl_multiview_replogle_rpe1_essential_unfiltered": "rpe1",
}


def parse_metrics_json(json_path: Path) -> dict | None:
    """Parse a tabicl_multiview_val_metrics.json file."""
    try:
        with open(json_path) as f:
            data = json.load(f)
        summary = data.get("summary", {})
        return {
            "val_mse_top20": summary.get("val_mse_top20_de"),
            "val_cos_top20": summary.get("val_cos_top20_de"),
            "test_mse_top20": summary.get("test_mse_top20_de"),
            "test_cos_top20": summary.get("test_cos_top20_de"),
        }
    except (json.JSONDecodeError, KeyError, FileNotFoundError):
        return None


def find_all_results() -> list[dict]:
    """Find all v4 results across SLURM output directories."""
    rows = []
    exp_id = 0

    for project_dir in sorted(V4_PROJECTS):
        project_name = project_dir.name
        # Determine experiment type from project name
        exp_type = project_name.replace("tabicl_v4_", "")

        # Determine modality set
        if "_ft" in exp_type:
            modality_set = "fine_tuning"
            exp_type = exp_type.replace("_ft", "")
        elif "_topmod" in exp_type:
            modality_set = "top_modalities"
            exp_type = exp_type.replace("_topmod", "")
        elif "allmod" in exp_type:
            modality_set = "all_embeddings_presage"
        else:
            modality_set = "top_modalities"  # default

        # Walk through date/time subdirs
        for date_dir in sorted(project_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            for time_dir in sorted(date_dir.iterdir()):
                if not time_dir.is_dir():
                    continue

                # Find metrics files
                metrics_files = list(time_dir.rglob("tabicl_multiview_val_metrics.json"))
                if not metrics_files:
                    # Check sweep subdirs
                    for sub in sorted(time_dir.iterdir()):
                        if sub.is_dir():
                            mf = list(sub.rglob("tabicl_multiview_val_metrics.json"))
                            metrics_files.extend(mf)

                for mf in metrics_files:
                    metrics = parse_metrics_json(mf)
                    if metrics is None:
                        continue

                    # Determine dataset from hydra config
                    config_name = "unknown"
                    overrides_path = mf.parent / ".hydra" / "overrides.yaml"
                    config_path = mf.parent / ".hydra" / "config.yaml"

                    # Try to get config name from hydra
                    if overrides_path.exists():
                        try:
                            with open(overrides_path) as f:
                                content = f.read()
                                for cfg_key, ds_name in DATASET_MAP.items():
                                    if cfg_key in content:
                                        config_name = cfg_key
                                        break
                        except Exception:
                            pass

                    if config_name == "unknown" and config_path.exists():
                        try:
                            with open(config_path) as f:
                                content = f.read()
                                for cfg_key, ds_name in DATASET_MAP.items():
                                    if cfg_key in content:
                                        config_name = cfg_key
                                        break
                        except Exception:
                            pass

                    dataset = DATASET_MAP.get(config_name, "unknown")

                    # Infer dataset from project name if still unknown
                    if dataset == "unknown":
                        for ds_short in ["hepg2", "jurkat", "k562_gw", "k562", "rpe1"]:
                            if ds_short in project_name:
                                dataset = ds_short
                                break

                    val_mse = metrics.get("val_mse_top20")
                    status = "keep"
                    if val_mse is not None and val_mse > 10:
                        status = "crash"

                    rows.append({
                        "dataset": dataset,
                        "exp_id": exp_id,
                        "modality_set": modality_set,
                        "exp_type": exp_type,
                        "val_mse_top20": val_mse,
                        "val_cos_top20": metrics.get("val_cos_top20"),
                        "test_mse_top20": metrics.get("test_mse_top20"),
                        "test_cos_top20": metrics.get("test_cos_top20"),
                        "status": status,
                        "description": f"{config_name},{mf.parent.name}",
                    })
                    exp_id += 1

    return rows


def main():
    rows = find_all_results()
    if not rows:
        print("No results found yet. Check SLURM job status.")
        sys.exit(0)

    df = pd.DataFrame(rows)
    # Sort by dataset then val_mse
    df = df.sort_values(["dataset", "val_mse_top20"])

    output_path = Path(__file__).parent / "multi_dataset_v4_results.tsv"
    df.to_csv(output_path, sep="\t", index=False)
    print(f"Wrote {len(df)} results to {output_path}")

    # Print summary
    print("\n=== v4 Results Summary ===")
    for ds in ["hepg2", "jurkat", "k562", "k562_gw", "rpe1"]:
        ds_df = df[(df["dataset"] == ds) & (df["status"] == "keep")]
        if ds_df.empty:
            print(f"\n{ds}: no results yet")
            continue
        best = ds_df.iloc[0]
        print(f"\n{ds}: {len(ds_df)} experiments")
        print(f"  Best val MSE: {best['val_mse_top20']:.6f} ({best['exp_type']}, {best['modality_set']})")
        if best["test_mse_top20"] is not None:
            print(f"  Best test MSE: {best['test_mse_top20']:.6f}")


if __name__ == "__main__":
    main()
