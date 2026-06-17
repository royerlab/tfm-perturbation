"""Process zscape zebrafish perturbation atlas for Prophet training.

Input:
    /hpc/projects/icd.fast.ops/multpert/zscape/zscape_perturb_full.h5ad

Output (in same directory):
    - zscape_pseudobulk_embryo.h5ad: embryo-level pseudobulk (sum, normalized + log1p)
    - cell_type_proportions_per_embryo.csv
    - prophet_train_df.csv: (cell_line, iv1, iv2, phenotype, value, embryo)
    - prophet_cl_embedding.csv: cell state embeddings (99 cell types x 300 HVGs)
    - prophet_iv_embedding.csv: treatment embeddings (perturbation targets x 300 PCA)
    - prophet_ph_embedding.csv: phenotype embeddings (5 timepoints x 99 cell type proportions)
"""

import gc
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

# /hpc/projects/data.science/yangjoon.kim/rnaquarium_gene_embedding_analysis/esm2_15B_embeddings_gene_names.csv


# --- Config ---
DATA_DIR = Path("/hpc/projects/icd.fast.ops/multpert/zscape")
RAW_PATH = DATA_DIR / "zscape_perturb_full.h5ad"

CELL_TYPE_COL = "cell_type_broad"
N_HVG_CL = 300  # HVGs for cell state embedding
N_HVG_IV = 2000  # HVGs for treatment embedding SVD
N_PCA = 300  # SVD components for treatment embedding
MIN_CELLS_PER_CT_TP = 10  # drop cells whose (cell_type, timepoint) has <= this count

# All control gene targets → "control"
CONTROLS = {
    "ctrl-inj",
    "ctrl-hgfa",
    "ctrl-mafba",
    "ctrl-met",
    "ctrl-noto",
    "ctrl-tbx16",
}

# Double perturbation → component genes
COMBOS = {
    "cdx4-cdx1a": ["cdx4", "cdx1a"],
    "tbx16-msgn1": ["tbx16", "msgn1"],
    "tbx16-tbx16l": ["tbx16", "tbx16l"],
    "tfap2a-foxd3": ["tfap2a", "foxd3"],
    "wnt3a-wnt8": ["wnt3a", "wnt8"],
}

# Mut variants → base gene for embedding lookup
MUTS = {
    "hgfa-mut": "hgfa",
    "mafba-mut": "mafba",
    "met-mut": "met",
    "noto-mut": "noto",
    "tbx16-mut": "tbx16",
}


def _get_perturbation_genes():
    """Collect all gene names needed for intervention embeddings."""
    genes = set()
    for base in MUTS.values():
        genes.add(base)
    for components in COMBOS.values():
        genes.update(components)
    # Single perturbation genes (not combo, not mut)
    single = {
        "cdx4",
        "egr2b",
        "epha4a",
        "foxd3",
        "foxi1",
        "hand2",
        "hgfa",
        "hoxb1a",
        "mafba",
        "met",
        "noto",
        "phox2a",
        "smo",
        "tbx1",
        "tbx16",
        "tbxta",
        "tfap2a",
        "zc4h2",
    }
    genes.update(single)
    return genes


def _map_target_to_embedding(target, gene_emb_lookup):
    """Map a perturbation target to its embedding vector."""
    n_comp = gene_emb_lookup.shape[1]

    # Mut variant → base gene
    if target in MUTS:
        base = MUTS[target]
        if base in gene_emb_lookup.index:
            return gene_emb_lookup.loc[base].values
        print(f"  WARNING: base gene '{base}' not found for '{target}'")
        return np.zeros(n_comp)

    # Combo → average of available component genes
    if target in COMBOS:
        components = COMBOS[target]
        available = [g for g in components if g in gene_emb_lookup.index]
        missing = [g for g in components if g not in gene_emb_lookup.index]
        if missing:
            print(
                f"  Note: {missing} not in gene list for '{target}', using {available}"
            )
        if available:
            return np.mean([gene_emb_lookup.loc[g].values for g in available], axis=0)
        print(f"  WARNING: no component genes found for '{target}'")
        return np.zeros(n_comp)

    # Single gene
    if target in gene_emb_lookup.index:
        return gene_emb_lookup.loc[target].values
    print(f"  WARNING: gene '{target}' not found")
    return np.zeros(n_comp)


def main():
    # --- Load ---
    print("Loading raw data...")
    adata = ad.read_h5ad(RAW_PATH)
    adata.var_names_make_unique()
    print(f"  Shape: {adata.shape}")

    # --- Unify control labels ---
    gt = adata.obs["gene_target"].astype(str)
    gt[gt.isin(CONTROLS)] = "control"
    adata.obs["gene_target"] = pd.Categorical(gt)

    # --- Drop rare (cell_type, timepoint) pairs ---
    print(
        f"Filtering (cell_type, timepoint) pairs with <= {MIN_CELLS_PER_CT_TP} cells..."
    )
    pair_counts = adata.obs.groupby([CELL_TYPE_COL, "timepoint"], observed=True).size()
    valid_pairs = pair_counts[pair_counts > MIN_CELLS_PER_CT_TP].index
    pair_idx = pd.MultiIndex.from_arrays(
        [adata.obs[CELL_TYPE_COL], adata.obs["timepoint"]]
    )
    keep_mask = pair_idx.isin(valid_pairs)
    n_before = adata.n_obs
    adata = adata[keep_mask].copy()
    print(
        f"  Kept {adata.n_obs:,} / {n_before:,} cells "
        f"({n_before - adata.n_obs:,} dropped, "
        f"{len(pair_counts) - len(valid_pairs)} (ct, tp) pairs removed)"
    )
    valid_ct_tp = {(ct, int(tp)) for ct, tp in valid_pairs}

    # --- Cell type proportions per embryo ---
    print("Computing cell type proportions per embryo...")
    obs = adata.obs
    ct_counts = (
        obs.groupby(["embryo", CELL_TYPE_COL], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    ct_props = ct_counts.div(ct_counts.sum(axis=1), axis=0)
    cell_types = sorted(ct_props.columns.tolist())
    ct_props = ct_props[cell_types]  # consistent ordering

    emb_meta = (
        obs.groupby("embryo", observed=True)
        .agg(
            timepoint=("timepoint", "first"),
            gene_target=("gene_target", "first"),
            n_cells=(CELL_TYPE_COL, "size"),
        )
        .loc[ct_props.index]
    )

    props_df = pd.concat([emb_meta, ct_props], axis=1)
    props_df.to_csv(DATA_DIR / "cell_type_proportions_per_embryo.csv")
    print(f"  Saved cell_type_proportions_per_embryo.csv: {props_df.shape}")

    # --- Embryo-level pseudobulk ---
    print("Creating embryo-level pseudobulk...")
    pb = sc.get.aggregate(adata, by="embryo", func="sum")
    pb.X = pb.layers["sum"]
    del pb.layers["sum"]
    pb.obs = pb.obs.join(emb_meta)
    sc.pp.normalize_total(pb, target_sum=1e4)
    sc.pp.log1p(pb)
    pb.write_h5ad(DATA_DIR / "zscape_pseudobulk_embryo.h5ad")
    print(f"  Saved zscape_pseudobulk_embryo.h5ad: {pb.shape}")
    del pb
    gc.collect()

    # --- Control cells for embeddings ---
    print("Subsetting to control cells...")
    ctrl = adata[adata.obs.gene_target == "control"].copy()
    n_ctrl = ctrl.n_obs
    del adata
    gc.collect()

    sc.pp.normalize_total(ctrl, target_sum=1e4)
    sc.pp.log1p(ctrl)
    print(f"  Control cells: {n_ctrl}")

    # --- Cell state embedding (300 HVGs pseudobulk per cell type) ---
    print("Computing cell state embedding...")
    sc.pp.highly_variable_genes(ctrl, n_top_genes=N_HVG_CL, subset=False)
    hvgs_cl = ctrl.var_names[ctrl.var.highly_variable].tolist()

    agg_ct = sc.get.aggregate(ctrl, by=CELL_TYPE_COL, func="mean")
    agg_ct.X = agg_ct.layers["mean"]
    X_cl = agg_ct[:, hvgs_cl].X
    if sp.issparse(X_cl):
        X_cl = X_cl.toarray()
    X_cl_scaled = StandardScaler().fit_transform(X_cl)

    cl_emb = pd.DataFrame(
        X_cl_scaled,
        index=[s.lower() for s in agg_ct.obs_names],
        columns=range(N_HVG_CL),
    )
    cl_emb.index.name = "cell_type"
    cl_emb.to_csv(DATA_DIR / "prophet_cl_embedding.csv")
    print(f"  Saved prophet_cl_embedding.csv: {cl_emb.shape}")

    # --- Treatment embedding (gene-level SVD, 2000 HVGs) ---
    print("Computing treatment embedding...")
    pert_genes = _get_perturbation_genes()

    sc.pp.highly_variable_genes(ctrl, n_top_genes=N_HVG_IV, subset=False)
    # Force-include perturbation target genes
    n_forced = 0
    for g in pert_genes:
        if g in ctrl.var_names and not ctrl.var.loc[g, "highly_variable"]:
            ctrl.var.loc[g, "highly_variable"] = True
            n_forced += 1
    if n_forced:
        print(f"  Force-included {n_forced} perturbation genes in HVGs")

    hvg_mask = ctrl.var.highly_variable
    ctrl_hvg = ctrl[:, hvg_mask]
    gene_names = ctrl_hvg.var_names.tolist()
    print(f"  SVD on {len(gene_names)} genes x {ctrl_hvg.n_obs} cells")

    X_t = ctrl_hvg.X.T
    if sp.issparse(X_t):
        X_t = sp.csr_matrix(X_t)

    n_comp = min(N_PCA, X_t.shape[0] - 1, X_t.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    gene_emb_all = svd.fit_transform(X_t)
    print(f"  SVD explained variance: {svd.explained_variance_ratio_.sum():.3f}")

    gene_emb_all = StandardScaler().fit_transform(gene_emb_all)
    gene_emb_lookup = pd.DataFrame(
        gene_emb_all, index=gene_names, columns=range(n_comp)
    )

    del ctrl, ctrl_hvg, X_t, gene_emb_all
    gc.collect()

    # Map each perturbation target to its embedding
    pert_targets = sorted(
        set(props_df[props_df.gene_target != "control"].gene_target.unique())
    )
    iv_rows = {}
    for t in pert_targets:
        iv_rows[t] = _map_target_to_embedding(t, gene_emb_lookup)

    iv_rows["negative_gene"] = np.zeros(n_comp)
    iv_rows["negative_drug"] = np.zeros(n_comp)

    iv_emb = pd.DataFrame(iv_rows).T
    iv_emb.columns = range(n_comp)
    iv_emb.insert(0, "type", "gene")
    iv_emb.index.name = "gene"
    iv_emb.to_csv(DATA_DIR / "prophet_iv_embedding.csv")
    print(f"  Saved prophet_iv_embedding.csv: {iv_emb.shape}")

    # --- Phenotype embedding (timepoint cell type proportions from controls) ---
    print("Computing phenotype embedding...")
    ctrl_obs = obs[obs.gene_target == "control"]
    ctrl_ct_counts = (
        ctrl_obs.groupby(["timepoint", CELL_TYPE_COL], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    ctrl_ct_props = ctrl_ct_counts.div(ctrl_ct_counts.sum(axis=1), axis=0)
    # Ensure all cell types present in consistent order
    for ct in cell_types:
        if ct not in ctrl_ct_props.columns:
            ctrl_ct_props[ct] = 0.0
    ctrl_ct_props = ctrl_ct_props[cell_types]

    ph_values = StandardScaler().fit_transform(ctrl_ct_props.values)
    ph_emb = pd.DataFrame(
        ph_values,
        index=[f"{int(tp)}hpf" for tp in ctrl_ct_props.index],
        columns=range(len(cell_types)),
    )
    ph_emb.index.name = "phenotype"
    ph_emb.to_csv(DATA_DIR / "prophet_ph_embedding.csv")
    print(f"  Saved prophet_ph_embedding.csv: {ph_emb.shape}")

    # --- Prophet training DataFrame ---
    # Average proportions across embryos within each (gene_target, timepoint)
    # so that each row is one (cell_type x perturbation x timepoint) observation.
    print("Creating Prophet training DataFrame...")
    props_df["iv1"] = props_df["gene_target"].apply(
        lambda g: "negative_gene" if g == "control" else g
    )
    cond_props = props_df.groupby(["iv1", "timepoint"], observed=True)[
        cell_types
    ].mean()

    rows = []
    for (iv1, tp), means in cond_props.iterrows():
        tp_int = int(tp)
        tp_str = f"{tp_int}hpf"
        for ct in cell_types:
            if (ct, tp_int) not in valid_ct_tp:
                continue
            rows.append(
                {
                    "cell_line": ct.lower(),
                    "iv1": iv1.lower(),
                    "iv2": "negative_gene",
                    "phenotype": tp_str,
                    "value": float(means[ct]),
                }
            )

    prophet_df = pd.DataFrame(rows)
    prophet_df.to_csv(DATA_DIR / "prophet_train_df.csv", index=False)
    print(f"  Saved prophet_train_df.csv: {prophet_df.shape}")
    print(f"    cell_lines: {prophet_df.cell_line.nunique()}")
    print(f"    iv1 values: {prophet_df.iv1.nunique()}")
    print(f"    phenotypes: {prophet_df.phenotype.nunique()}")
    n_conditions = prophet_df.groupby(["iv1", "phenotype"]).ngroups
    print(f"    unique (iv1 x phenotype) conditions: {n_conditions}")

    print("\nDone!")


if __name__ == "__main__":
    main()
