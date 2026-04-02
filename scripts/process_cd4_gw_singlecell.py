"""Download and process CD4 GW single-cell data for the benchmark.

Downloads D1 and D2 Stim48hr single-cell h5ad from S3, filters to quality
cells with assigned targeting/non-targeting guides, applies normalize_total +
log1p, and saves as perturb_processed.h5ad matching the benchmark format
(like nadig_hepg2).

Usage:
    python scripts/process_cd4_gw_singlecell.py
    python scripts/process_cd4_gw_singlecell.py --donor D1
    python scripts/process_cd4_gw_singlecell.py --donor D2
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc

S3_BUCKET = "s3://genome-scale-tcell-perturb-seq/marson2025_data"
DOWNLOAD_DIR = Path("/hpc/projects/icd.fast.ops/multpert/cd4_gw/singlecell")
OUTPUT_BASE = Path("/hpc/projects/icd.fast.ops/multpert/presage/data")

DONORS = {"D1": "cd4_gw_d1", "D2": "cd4_gw_d2"}
CONDITION = "Stim48hr"


def download_h5ad(donor: str) -> Path:
    """Download single-cell h5ad from S3 if not already present."""
    filename = f"{donor}_{CONDITION}.assigned_guide.h5ad"
    local_path = DOWNLOAD_DIR / filename
    if local_path.exists():
        print(f"  Already downloaded: {local_path}")
        return local_path

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    s3_path = f"{S3_BUCKET}/{filename}"
    print(f"  Downloading {s3_path} ...")
    subprocess.run(
        [
            sys.executable.replace("python", "aws").replace(
                "bin/aws", "bin/aws"
            ),
            "s3",
            "cp",
            "--no-sign-request",
            s3_path,
            str(local_path),
        ],
        check=True,
    )
    print(f"  Downloaded: {local_path}")
    return local_path


def download_h5ad_aws(donor: str) -> Path:
    """Download single-cell h5ad from S3 if not already present."""
    filename = f"{donor}_{CONDITION}.assigned_guide.h5ad"
    local_path = DOWNLOAD_DIR / filename
    if local_path.exists():
        print(f"  Already downloaded: {local_path}")
        return local_path

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    s3_path = f"{S3_BUCKET}/{filename}"
    print(f"  Downloading {s3_path} ...")
    aws_bin = Path(sys.executable).parent / "aws"
    subprocess.run(
        [str(aws_bin), "s3", "cp", "--no-sign-request", s3_path, str(local_path)],
        check=True,
    )
    print(f"  Downloaded: {local_path}")
    return local_path


def process_donor(donor: str, dataset_name: str) -> None:
    """Process one donor: filter, normalize, save."""
    print(f"\n{'=' * 60}")
    print(f"Processing: {dataset_name} (donor {donor}, {CONDITION})")
    print(f"{'=' * 60}")

    # Download
    h5ad_path = download_h5ad_aws(donor)

    # Load
    print("  Loading single-cell data...")
    adata = ad.read_h5ad(h5ad_path)
    print(f"  Raw shape: {adata.shape}")

    # Filter low-quality cells
    if "low_quality" in adata.obs:
        n_before = adata.n_obs
        adata = adata[~adata.obs["low_quality"].astype(bool)].copy()
        print(f"  Removed {n_before - adata.n_obs} low-quality cells: {adata.shape}")

    # Filter to targeting + non-targeting guides only
    valid_types = {"targeting", "non-targeting"}
    if "guide_type" in adata.obs:
        mask = adata.obs["guide_type"].isin(valid_types)
        n_before = adata.n_obs
        adata = adata[mask].copy()
        print(f"  Kept targeting + non-targeting: {adata.shape} (removed {n_before - adata.n_obs})")

    # Filter multi-guide cells
    if "guide_id" in adata.obs:
        mask = adata.obs["guide_id"] != "multi-guide"
        n_before = adata.n_obs
        adata = adata[mask].copy()
        print(f"  Removed multi-guide cells: {adata.shape} (removed {n_before - adata.n_obs})")

    # Create perturbation column: gene name for targeting, "control" for non-targeting
    pert = adata.obs["perturbed_gene_name"].astype(str).copy()
    pert[adata.obs["guide_type"] == "non-targeting"] = "control"
    adata.obs["perturbation"] = pert.values
    print(f"  Unique perturbations: {adata.obs['perturbation'].nunique()}")
    print(f"  Control cells: {(adata.obs['perturbation'] == 'control').sum()}")

    # Normalize: normalize_total + log1p (matching hepg2/jurkat format)
    print("  Normalizing (normalize_total + log1p)...")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    print(f"  X range: [{adata.X.min():.3f}, {adata.X.max():.3f}]")

    # Save
    out_dir = OUTPUT_BASE / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "perturb_processed.h5ad"
    print(f"  Saving to {out_path}...")
    adata.write_h5ad(out_path)
    print(f"  Saved: {out_path} ({adata.shape})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--donor", choices=["D1", "D2"], default=None,
                        help="Process single donor (default: both)")
    args = parser.parse_args()

    donors = {args.donor: DONORS[args.donor]} if args.donor else DONORS
    for donor, dataset_name in donors.items():
        process_donor(donor, dataset_name)

    print(f"\n{'=' * 60}")
    print("Done!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
