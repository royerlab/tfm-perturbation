# Zebrafish perturb-seq scripts

## `combine_micdrop_zscape.py` — joint MIC-Drop-seq + zscape AnnData

Merges `/hpc/projects/icd.fast.ops/multpert/mic-drop-seq/micdrop_int_xfer.h5ad`
and `/hpc/projects/icd.fast.ops/multpert/zscape/zscape_perturb_full.h5ad` into
a single harmonized object at
`/hpc/projects/icd.fast.ops/multpert/micdrop_zscape_joint.h5ad` (3.2 GB).

```bash
python scripts/zebrafish/combine_micdrop_zscape.py \
    [--micdrop PATH] [--zscape PATH] [--out PATH]
```

### Joint object

- **Shape:** 2,856,120 × 25,570 (mic-drop-seq 168,985 + zscape 2,687,135; gene intersection)
- **`X`:** float32 CSR (raw counts only; normalized Seurat layer from mic-drop-seq discarded)
- **`obs`:** `perturbation`, `timepoint`, `dataset`, `tissue`, `dataset_src` — all NaN-free
- **`var`:** `highly_variable` (3,000), `highly_variable_rank`, `means`, `variances`,
  `variances_norm`, `highly_variable_nbatches`, **`feature_selected`** (3,027 = HVG ∪
  perturbation target genes)

### Curation rules

| | MIC-Drop-seq | zscape |
|---|---|---|
| Doublets | `feature_call` containing `\|` (63,370 cells) removed | — |
| `perturbation` | `class` gene symbol; `Non-Targeting-*` singlets and `NA` cells → `control` | `gene_target`; `ctrl-*` → `control`; `*-mut` → base gene; combinatorials (`X-Y`) kept as-is |
| `timepoint` | 24 (added; MIC-Drop-seq is 24 hpf only) | unchanged (18/24/36/48/72) |
| `tissue` | argmax of `prediction.score.*` columns → broad category → harmonized vocabulary | `obs['tissue']` → harmonized vocabulary |

### Tissue harmonization

Both datasets are crosswalked to a 24-class vocabulary defined in
`MICDROP_TO_TISSUE` / `ZSCAPE_TO_TISSUE` in the script. Example mappings:
`neural`/`glial`/`spinal.cord` → `CNS`; `Cranial NC` → `Mesenchyme`;
`Retina` → `Eye`; `erythrocytes`/`immune` → `Blood`. One class (`Ionocyte`)
is mic-drop-only because zscape lacks an ionocyte tissue label; `Other`
catches blastomeres, doublets, unknown-technical (~2,823 cells total).

### HVG selection

`sc.pp.highly_variable_genes(flavor="seurat_v3", n_top_genes=3000, batch_key="dataset")`
on raw counts of the joint object. `feature_selected` = HVGs ∪ the 65 of 66
perturbation target genes present in the shared gene set (`wnt8`, 2nd
component of zscape's `wnt3a-wnt8` combinatorial, is the only target missing).

## Other scripts

- `convert_micdrop_rds_to_h5ad.R` — converts the MIC-Drop-seq Seurat RDS to
  h5ad; drops obs columns with non-ASCII bytes (`predicted.celltype`,
  `predicted.id`) so anndata-python can read the file.
- `process_zscape.py` — embryo-level pseudobulk + Prophet training inputs
  (cell-state / treatment / phenotype embeddings). Source of the
  `ZSCAPE_CONTROLS` and `ZSCAPE_MUTS` label constants reused here.
- `create_cv_splits.py`, `train_prophet_zscape.py`, `train_baselines_zscape.py`,
  `prophet_config.yaml`, `submit_*.sh` — Prophet training pipeline over zscape.
