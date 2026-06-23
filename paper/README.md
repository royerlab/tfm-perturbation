# Paper Directory

## Structure

```
paper/
  manuscript.tex          # Main LaTeX source (NeurIPS 2026 format)
  references.bib          # BibTeX references
  neurips_2026.sty        # NeurIPS style file
  checklist.tex           # NeurIPS checklist (not included in manuscript)
  figures/                # Generated figures (PDF + PNG)
    pseudobulk_boxplots.pdf           # Fig 1: 4x5 boxplot grid (metrics x datasets)
    context_sweep.pdf                 # Fig 2: Cell-level context sweep
    pseudobulk_boxplots_multimodal.pdf # Fig 3: Multi-modal variant of Fig 1
    pct_train_sweep.pdf               # Fig 4: Data efficiency sweep
    decomposition_comparison.pdf      # Fig 5: PCA vs ICA/NMF+ICA (appendix)
    pca_sweep.pdf                     # Fig 6: PCA dimension sweep (appendix)
    modality_loo.pdf                  # Fig 7: Modality LOO ablation (appendix)
  tables/                 # LaTeX table fragments (included via \input{})
    cd4_gw_results.tex        # Table 1: CD4 genome-wide results
    cell_eval_hvg5k.tex       # Table 2: Cell-level OT results
                              # Table 3: OT vs NN comparison (inline in manuscript.tex)
  scripts/                # Reproducible figure generation
    make_pseudobulk_boxplots.py       # Generates Fig 1 + Fig 3 (--multimodal flag)
    make_pct_train_sweep.py           # Generates Fig 4
    make_context_sweep.py             # Generates Fig 2
    make_decomposition_comparison.py  # Generates Fig 5
    make_pca_sweep.py                 # Generates Fig 6
    make_modality_loo.py              # Generates Fig 7
```

## Reproducing the paper from a clean clone

The `paper/` folder is fully self-contained: every figure and table is
regenerated from the raw CSVs in `paper/tables/raw/` by the scripts in
`paper/scripts/`, and the manuscript builds with a standard LaTeX
distribution. No cluster access or W&B account required.

### 1. Python dependencies (figures + tables)

The figure / table maker scripts only need a minimal scientific-Python
stack. Install via the `paper` extra in the top-level `pyproject.toml`:

```bash
# from repo root, after cloning
pip install -e ".[paper]"
# or, with uv:
uv pip install -e ".[paper]"
```

This pulls in: `matplotlib`, `numpy`, `pandas`, `scipy`, `swiftascmaps`
(custom colour palette package). It deliberately skips the heavy ML deps
(`torch`, `scanpy`, `tabicl`, `tabpfn`, `catboost`) which are only needed
for *running* experiments, not for *plotting* their results.

If you want the full experiment stack (rerun training jobs, refresh the
raw CSVs from the cluster), install the base dependencies:

```bash
pip install -e .
```

### 2. LaTeX dependencies

The manuscript compiles with `pdflatex` and `bibtex` from a standard
TeX Live install. On Debian / Ubuntu:

```bash
sudo apt-get install -y \
  texlive-latex-base \
  texlive-latex-recommended \
  texlive-latex-extra \
  texlive-fonts-recommended \
  texlive-bibtex-extra
```

On macOS (Homebrew): `brew install --cask mactex-no-gui` (or the smaller
`basictex`, then `tlmgr install booktabs microtype multirow subcaption
xcolor wrapfig`).

The vendored style files in `paper/` (`neurips_2026.sty`,
`nicefrac.sty`, `trimspaces.sty`, `environ.sty`, `wrapfig.sty`) ship with
the repo so a minimal TeX install is sufficient.

LaTeX packages explicitly used (mostly part of `texlive-latex-recommended`):
`amsfonts`, `amsmath`, `booktabs`, `graphicx`, `hyperref`, `microtype`,
`multirow`, `nicefrac` (vendored), `subcaption`, `url`, `wrapfig`
(vendored), `xcolor`, plus `inputenc` / `fontenc` (base).

### 3. Build the PDF

```bash
cd paper
pdflatex -interaction=nonstopmode manuscript.tex
bibtex manuscript
pdflatex -interaction=nonstopmode manuscript.tex
pdflatex -interaction=nonstopmode manuscript.tex
```

### 4. Regenerate every figure and table from the raw CSVs

```bash
# from repo root
for f in paper/scripts/make_*.py; do python "$f"; done
python paper/scripts/make_pseudobulk_boxplots.py --multimodal  # appendix variant
```

Each `make_*.py` reads only from `paper/tables/raw/*.csv` and writes
to `paper/figures/` or `paper/tables/`. The scripts are pure Python and
deterministic — no GPU, no network, no cluster.

## Regenerating Figures

### Main benchmark (Figures 1 & 3, Tables 1a & 1b)

All main benchmark figures and tables are generated from a single notebook:

```bash
cd /path/to/pfn_perturbation
SCIPY_ARRAY_API=1 jupyter nbconvert --to notebook --execute --inplace \
    notebooks/tabicl_vs_presage_comparison.ipynb --ExecutePreprocessor.timeout=600
```

**W&B data sources:**
- `presage_final` — Multi-modal features: Mean Baseline, Bootstrap, CatBoost, PRESAGE, TabPFN, TabICL
- `presage_final_perturbseq` — Perturb-seq features: CatBoost, PRESAGE, TabPFN, TabICL, scGPT, scLAMBDA
  (Mean Baseline and Bootstrap are reused from `presage_final`)

**Outputs:**
- `paper/figures/boxplot_multimodal_*.pdf` — 4 boxplot figures (one per metric)
- `paper/figures/boxplot_perturbseq_*.pdf` — 4 boxplot figures (one per metric)
- `paper/tables/pseudobulk_multimodal.tex` — LaTeX table for multi-modal results
- `paper/tables/pseudobulk_perturbseq.tex` — LaTeX table for Perturb-seq results

**Color scheme** (defined in `src/pfn_perturbation/plotting.py`):
- Controls (Mean, Bootstrap): grays
- Learned models: distinct hues (CatBoost green, PRESAGE orange, scGPT pink, scLAMBDA lime)
- TabPFN / TabICL: same blue family (light `#b3c4e6` / dark `#8da0cb`)

### Data efficiency and context sweep

`pct_train_sweep.pdf` and `context_sweep.pdf` are generated by their respective scripts:

```bash
python paper/scripts/make_pct_train_sweep.py
python paper/scripts/make_context_sweep.py
```

### Decomposition comparison (Appendix Figure 5)

Compares PCA vs ICA and NMF+ICA decompositions across HepG2, Jurkat, and RPE1 datasets. Shows catastrophic failure of non-PCA methods (+169% to +1102% relMSE increase).

```bash
python paper/scripts/make_decomposition_comparison.py
```

**Data source:** internal experiment logs (not distributed); the filtered values consumed by the figure are checked in under `paper/tables/raw/`.
- PCA baselines: rows with `exp_type == "p1:baselines_topmod"`
- ICA variants: rows matching `icaexp|icaseeds|icaparallel` (best per dataset shown)
- NMF+ICA: rows matching `nmfica` (excluding `_ft` fine-tuned variants)
- Datasets with NMF/ICA data: hepg2, jurkat, rpe1 (no k562; jurkat has no ICA-only)

**Output:** `figures/decomposition_comparison.{pdf,png}`

### PCA dimension sweep (Appendix Figure 6)

Shows effect of output PCA dimensions ($d_y$: 16--96) and input PCA dimensions ($d_x$: 32--192) on TabICL performance for Jurkat 3-modality model.

```bash
python paper/scripts/make_pca_sweep.py
```

**Data source:** internal experiment logs (not distributed); the filtered values consumed by the figure are checked in under `paper/tables/raw/pca_sweep_raw.csv`.
- y_pca sweep: rows with `exp_type == "best3b_ypca"`, PCA values parsed from `key_params` column
- x_pca sweep: rows with `exp_type == "best3b_xpca"`, same parsing

**Key findings:**
- $d_y$: diminishing returns beyond 48, optimal at 80--96
- $d_x$: optimal at 64, degrades at 192 due to noise amplification

**Output:** `figures/pca_sweep.{pdf,png}`

### Modality leave-one-out (Appendix Figure 7)

Horizontal bar chart showing the impact of dropping each of 6 embedding modalities from the Jurkat TabICL multiview model. DINO v3 was excluded (removed in latest experiment iteration).

```bash
python paper/scripts/make_modality_loo.py
```

**Data source:** internal experiment logs (not distributed); the filtered values consumed by the figure are checked in under `paper/tables/raw/modality_loo_raw.csv`.
- LOO rows: filtered to `exp_type` keys in `MODALITY_NAMES` dict AND `n_modalities=6` in `key_params`
- 6-mod baseline: `exp_type == "ridge_7mod"` (best stacking alpha, val_mse ≈ 0.687)
- DINO v3 modality has been removed from the project

**Key findings:**
- Structure (high-res) most impactful: dropping it increases relMSE by +5.0%
- ESM and BioGPT contribute minimally (+1.1% each)

**Output:** `figures/modality_loo.{pdf,png}`

## OT vs NN Comparison (Appendix Table 3)

Hardcoded in `manuscript.tex` (not a separate `.tex` file). Values were computed as the mean across 3 donors × 3 cell types from:

**Data source:** `/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/openproblems_hvg/cell_eval/all_agg_results.csv`

- `TabICL-HVG-pca100` = TabICL (OT) — base models use optimal-transport matching
- `TabICL-HVG-pca100-NN` = TabICL (NN) — nearest-neighbor matching variant
- Same naming for CatBoost variants

The CSV contains per-drug aggregated statistics (count, mean, std, min, 25%, 50%, 75%, max) for each model × donor × cell_type. The `mean` statistic rows were extracted and averaged across 9 combinations (3 donors × 3 cell types).

**Key result:** OT outperforms NN by ~20% on Pearson Δ for both TabICL and CatBoost.

## Raw Results CSVs

Raw per-fold / per-seed values for every paper table and figure are dumped
to `tables/raw/` so the repo is self-contained when W&B access is gone.

**Self-contained regeneration**: every `make_*.py` script in `scripts/`
reads only from `tables/raw/*.csv` — no cluster paths. So given the CSVs
already in the repo, `paper/` regenerates every figure and table purely
from in-folder artefacts.

To refresh the underlying CSVs from the cluster (one-off, requires cluster
access):

```bash
python paper/scripts/dump_raw_results.py
```

Then to regenerate every figure / table:

```bash
for f in paper/scripts/make_*.py; do python "$f"; done
python paper/scripts/make_pseudobulk_boxplots.py --multimodal  # appendix variant
```

The dump script is idempotent — it overwrites the CSVs from scratch each
time. See `tables/raw/README.md` for the file-by-file mapping (each CSV →
which paper table/figure it underlies, and which cluster directory the
values originally came from).

## Manuscript Text Additions (vs. original)

The following text sections were added to the manuscript to support ablation claims with evidence:

1. **Results §3.1** — Paragraph on perturbseq vs multi-modal feature degradation (29% worse with multi-modal on HepG2)
2. **Results §3.4** — OT vs NN matching comparison sentence with Table 3 reference
3. **Discussion** — "Modality selection" paragraph (LOO ablation, best-3 > 7-mod) with Figure 7 reference
4. **Discussion** — "Bootstrap dominance on ranking metrics" paragraph (Bootstrap > all models on cosine/AUROC/Recall)
5. **Discussion** — Updated "The role of PCA" paragraph with Figure 5 and 6 references and specific numbers
6. **Contributions** — Updated ablation bullet with specific findings (169--1102% NMF/ICA degradation, 48--96 optimal PCA, 3-mod > 7-mod)
7. **Appendix F** — New section "Ablation Studies" with Figures 5--7 and Table 3

## Table Formatting Conventions

- **Controls** (Mean Baseline, Bootstrap) are never bolded; they bracket the achievable performance range
- **Bold** marks the best-performing learned model per row/column
- In column-based tables, an 8pt `@{\hspace{8pt}}` gap separates control columns from model columns
- In row-based tables (CD4), a `\midrule` separates control rows from model rows

## Notes

- Bootstrap has 4 folds (not 5) for `replogle_k562_gw` and PRESAGE similarly; this is a data availability issue
- CatBoost perturbseq results have empty logs; only multi-modal CatBoost metrics are available locally
- scGPT and scLAMBDA per-fold metrics are not in local JSON files; they are sourced from the `cross_modal_perturbation` W&B project and hardcoded in the plotting script

To compile the PDF
```bash
pdflatex -interaction=nonstopmode manuscript.tex && bibtex manuscript && pdflatex -interaction=nonstopmode manuscript.tex && pdflatex -interaction=nonstopmode manuscript.tex
```