"""Merge mic-drop-seq and zscape into a joint AnnData on shared genes.

Usage:
    python scripts/zebrafish/combine_micdrop_zscape.py \\
        [--micdrop PATH] [--zscape PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

N_HVG = 3000

DEFAULT_MICDROP = Path(
    "/hpc/projects/icd.fast.ops/multpert/mic-drop-seq/micdrop_int_xfer.h5ad"
)
DEFAULT_ZSCAPE = Path(
    "/hpc/projects/icd.fast.ops/multpert/zscape/zscape_perturb_full.h5ad"
)
DEFAULT_OUT = Path("/hpc/projects/icd.fast.ops/multpert/micdrop_zscape_joint.h5ad")

# Mirrors scripts/zebrafish/process_zscape.py
ZSCAPE_CONTROLS = {
    "ctrl-inj",
    "ctrl-hgfa",
    "ctrl-mafba",
    "ctrl-met",
    "ctrl-noto",
    "ctrl-tbx16",
}
ZSCAPE_MUTS = {
    "hgfa-mut": "hgfa",
    "mafba-mut": "mafba",
    "met-mut": "met",
    "noto-mut": "noto",
    "tbx16-mut": "tbx16",
}

OBS_KEEP_MICDROP = [
    "perturbation",
    "timepoint",
    "dataset",
    "tissue",
    "curated_cell_type2",
    "class",
    "feature_call",
]
OBS_KEEP_ZSCAPE = [
    "perturbation",
    "timepoint",
    "dataset",
    "tissue",
    "gene_target",
]

# Harmonized tissue vocabulary — used for both datasets.
# Crosswalk from the mic-drop-seq paper's curated_cell_type2 (74 values,
# Supplementary Data 4) to the shared vocabulary.
MICDROP_TO_TISSUE = {
    # CNS
    "Hindbrain - Rhombomeres": "CNS",
    "Hindbrain - Rhombic Lip": "CNS",
    "Hindbrain - Committed": "CNS",
    "Hindbrain - Subventricular Zone": "CNS",
    "Midbrain": "CNS",
    "Midbrain - Dorsal": "CNS",
    "Midbrain - Optic Tectum": "CNS",
    "Midbrain / Hindbrain Boundary": "CNS",
    "Telencephalon": "CNS",
    "Telencephalon - Pallium": "CNS",
    "Diencephalon": "CNS",
    "Diencephalon - Ventral": "CNS",
    "Diencephalon - Dorsal": "CNS",
    "Diencephalon - Tuberculum": "CNS",
    "Diencephalon - Hypothalamus / POA": "CNS",
    "Spinal Cord - Proliferative": "CNS",
    "Spinal Cord - Radial Glia": "CNS",
    "Spinal Cord - Oligodendrocyte": "CNS",
    "Spinal Cord - Medial Floorplate": "CNS",
    "Spinal Cord - Lateral Floor Plate": "CNS",
    "Spinal Cord - CSF-contacting neurons": "CNS",
    "Spinal Cord - Cholinergic Motor Neurons": "CNS",
    "Spinal Cord - Hindbrain Motor Neurons": "CNS",
    "Cranial Ganglia": "CNS",
    "Gill Neurons": "CNS",
    # Eye
    "Retina - Progenitors": "Eye",
    "Retina - RPE": "Eye",
    "Lens Epithelium": "Eye",
    # Ear / Olfactory / Lateral line
    "Otic Placode": "Ear",
    "Olfactory epithelium": "Olfactory",
    "Olfactory Neurons": "Olfactory",
    "Olfactory Goblet": "Olfactory",
    "Lateral Line Primordium": "Lateral line",
    # Epidermis
    "Epidermis - Anterior": "Epidermis",
    "Epidermis - Midbody": "Epidermis",
    "Epidermis - Posterior Early": "Epidermis",
    "Epidermis - Posterior Late": "Epidermis",
    "Epidermis - Pharyngeal pouch": "Epidermis",
    "Periderm": "Epidermis",
    "Mucus Secreting": "Epidermis",
    "Placodal Ectoderm": "Epidermis",
    # Mesenchyme
    "Mesenchyme - Head": "Mesenchyme",
    "Mesenchyme - Progenitors": "Mesenchyme",
    "Mesenchyme - Cardiac": "Mesenchyme",
    "Mesenchyme - Pharyngeal Arches": "Mesenchyme",
    "Mesenchyme - Meninges Precursors": "Mesenchyme",
    # Muscle / paraxial mesoderm
    "Myotome": "Muscle",
    "Slow Muscle": "Muscle",
    "Cardiac Muscle": "Muscle",
    "Sclerotome": "Paraxial mesoderm",
    "Sclerotome - Chondrogenic": "Paraxial mesoderm",
    "Somites - Early": "Paraxial mesoderm",
    "Somites - Mid": "Paraxial mesoderm",
    "Somites - Late": "Paraxial mesoderm",
    "Presomitic Mesoderm": "Paraxial mesoderm",
    # Notochord / hatching gland
    "Notochord": "Notochord",
    "Hatching Gland": "Hatching gland",
    # Vasculature / Blood
    "Vasculature - Veins": "Vasculature",
    "Vasculature - Arteries": "Vasculature",
    "Hemangioblasts": "Blood",
    "Erythroblasts": "Blood",
    "Macrophages": "Blood",
    "Neutrophils": "Blood",
    # Endoderm
    "Gut Primordia": "Intestine",
    "Liver Primordia": "Liver",
    # Kidney
    "Pronephros": "Kidney",
    # Pigment
    "Melanoblasts": "Pigment",
    "Xanthoblasts": "Pigment",
    "Iridophores": "Pigment",
    "Pigment Cell Precursors": "Pigment",
    # Ionocyte
    "Ionocytes - H+": "Ionocyte",
    "Ionocytes - Na+": "Ionocyte",
    "Ionocyte - K+ secreting": "Ionocyte",
    "Ionocyte Progenitors": "Ionocyte",
}

ZSCAPE_TO_TISSUE = {
    "Central Nervous System": "CNS",
    "CNS/Neural crest": "CNS",
    "Peripheral Nervous System": "CNS",  # zebrafish PNS neurons cluster with CNS broadly
    "Cranial NC": "Mesenchyme",  # cranial neural crest → mesenchyme lineage at 24+ hpf
    "Eye": "Eye",
    "Retina": "Eye",
    "Epidermis": "Epidermis",
    "Pharynx": "Epidermis",
    "Pharyngeal Arch": "Mesenchyme",
    "Ear": "Ear",
    "Lateral Line": "Lateral line",
    "Olfactory": "Olfactory",
    "Heart": "Heart",
    "Endothelial": "Vasculature",
    "Blood": "Blood",
    "Liver": "Liver",
    "Intestine": "Intestine",
    "Kidney": "Kidney",
    "Endocrine": "Endocrine",
    "Pancreas": "Endocrine",
    "Notochord": "Notochord",
    "Hypochord": "Notochord",
    "Cranial Muscle (Late)": "Muscle",
    "Paraxial Mesoderm": "Paraxial mesoderm",
    "Head Mesoderm": "Mesenchyme",
    "Connective Tissue": "Mesenchyme",
    "Bone": "Mesenchyme",
    "Tooth": "Mesenchyme",
    "Fin": "Fin",
    "Pigment": "Pigment",
    "Hatching Gland": "Hatching gland",
    "Germ Line": "PGC",
    "Swim Bladder": "Endoderm",
    "nan": "Other",
}


def load_micdrop(path: Path) -> ad.AnnData:
    print(f"Loading mic-drop-seq: {path}")
    adata = ad.read_h5ad(path)
    print(f"  raw shape: {adata.shape}")

    # Match the paper's final dataset: keep cells with a curated cell-type label
    # (226,492 cells per Supp Data 4 / lineagemeta.rds). Drops both multi-gRNA
    # cells and scDblFinder doublets in one consistent filter.
    cct_raw = adata.obs["curated_cell_type2"]
    cct = cct_raw.astype(str)
    has_label = cct_raw.notna() & ~cct.isin({"nan", "NA", ""})
    print(
        f"  keeping {int(has_label.sum())} cells with curated cell-type label "
        f"(dropping {int((~has_label).sum())} without)"
    )
    adata = adata[has_label.values].copy()

    fc = adata.obs["feature_call"].astype(str)
    klass = adata.obs["class"].astype(str)
    pert = np.where(
        fc.str.startswith("Non-Targeting") | (fc == "NA"),
        "control",
        klass,
    )
    adata.obs["perturbation"] = pd.Categorical(pert)
    adata.obs["timepoint"] = np.int64(24)
    adata.obs["dataset"] = "micdrop"

    cct = adata.obs["curated_cell_type2"].astype(str)
    adata.obs["tissue"] = pd.Categorical(
        [MICDROP_TO_TISSUE.get(c, "Other") for c in cct]
    )
    unmapped = sorted(set(cct) - set(MICDROP_TO_TISSUE))
    if unmapped:
        print(f"  cell types routed to 'Other': {unmapped}")

    adata.X = adata.layers["counts"]
    adata.layers.clear()
    adata.obs = adata.obs[OBS_KEEP_MICDROP].copy()
    adata.uns = {}
    adata.obsm = {}
    adata.obsp = {}
    adata.varm = {}
    adata.varp = {}
    print(f"  curated shape: {adata.shape}")
    return adata


def load_zscape(path: Path) -> ad.AnnData:
    print(f"Loading zscape: {path}")
    adata = ad.read_h5ad(path)
    adata.var_names_make_unique()
    print(f"  raw shape: {adata.shape}")

    gt = adata.obs["gene_target"].astype(str)
    pert = gt.where(~gt.isin(ZSCAPE_CONTROLS), "control")
    pert = pert.map(lambda x: ZSCAPE_MUTS.get(x, x))
    adata.obs["perturbation"] = pd.Categorical(pert)
    adata.obs["dataset"] = "zscape"

    zscape_tissue = adata.obs["tissue"].astype(str)
    adata.obs["tissue"] = pd.Categorical(
        zscape_tissue.map(lambda x: ZSCAPE_TO_TISSUE.get(x, "Other"))
    )

    adata.obs = adata.obs[OBS_KEEP_ZSCAPE].copy()
    adata.uns = {}
    adata.obsm = {}
    adata.obsp = {}
    adata.varm = {}
    adata.varp = {}
    print(f"  curated shape: {adata.shape}")
    return adata


def to_csr_float32(adata: ad.AnnData) -> None:
    x = adata.X
    if not sp.issparse(x):
        x = sp.csr_matrix(x)
    elif x.format != "csr":
        x = x.tocsr()
    if x.dtype != np.float32:
        x = x.astype(np.float32)
    adata.X = x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--micdrop", type=Path, default=DEFAULT_MICDROP)
    ap.add_argument("--zscape", type=Path, default=DEFAULT_ZSCAPE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    micdrop = load_micdrop(args.micdrop)
    to_csr_float32(micdrop)

    zscape = load_zscape(args.zscape)
    to_csr_float32(zscape)

    shared = sorted(set(micdrop.var_names) & set(zscape.var_names))
    print(f"Shared genes: {len(shared)}")

    print("Concatenating...")
    joint = ad.concat(
        [micdrop, zscape],
        join="inner",
        axis=0,
        label="dataset_src",
        keys=["micdrop", "zscape"],
        index_unique="-",
    )
    joint.obs_names_make_unique()

    assert sp.issparse(joint.X) and joint.X.format == "csr"
    assert joint.X.dtype == np.float32
    assert joint.obs["timepoint"].isna().sum() == 0
    joint.obs["dataset"] = pd.Categorical(joint.obs["dataset"])
    print(f"Joint shape: {joint.shape}")

    print(f"Computing HVGs (seurat_v3, n_top_genes={N_HVG}, batch_key=dataset)...")
    sc.pp.highly_variable_genes(
        joint, flavor="seurat_v3", n_top_genes=N_HVG, batch_key="dataset"
    )
    hvg_mask = joint.var["highly_variable"].to_numpy()
    print(f"  HVGs selected: {int(hvg_mask.sum())}")

    var_set = set(joint.var_names)
    target_genes: set[str] = set()
    for p in joint.obs["perturbation"].astype(str).unique():
        if p == "control":
            continue
        if p in var_set:
            target_genes.add(p)  # single gene (may contain '-', e.g. nkx3-1)
        else:
            target_genes.update(p.split("-"))  # combinatorial label
    present = sorted(target_genes & var_set)
    missing = sorted(target_genes - var_set)
    print(f"Target genes kept: {len(present)} / {len(target_genes)}")
    if missing:
        print(f"  missing from shared var: {missing}")

    target_mask = joint.var_names.isin(present)
    joint.var["feature_selected"] = hvg_mask | target_mask
    print(
        f"feature_selected: {int(joint.var['feature_selected'].sum())} genes "
        f"(HVG ∪ targets, out of {joint.n_vars} shared)"
    )

    not_other = joint.obs["tissue"].astype(str) != "Other"
    n_drop = int((~not_other).sum())
    print(f"Dropping {n_drop} cells with tissue == 'Other' before write")
    joint = joint[not_other.values].copy()
    joint.obs["tissue"] = (
        joint.obs["tissue"].cat.remove_unused_categories()
        if hasattr(joint.obs["tissue"], "cat")
        else joint.obs["tissue"]
    )

    print(joint.obs["perturbation"].value_counts().head(10))
    print("Timepoints:", joint.obs["timepoint"].value_counts().to_dict())
    print("Datasets:", joint.obs["dataset"].value_counts().to_dict())
    print("Tissues:", joint.obs["tissue"].value_counts().to_dict())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing: {args.out}")
    joint.write_h5ad(args.out, compression="gzip")
    print("Done.")


if __name__ == "__main__":
    main()
