# scGPT & scLAMBDA Benchmark Results — Status & Recovery

## 1. Where Results Are Stored

All results live under:
```
/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/cross_modal_perturbation/
```

Each run produces a folder named `{model}_{dataset},{md5_hash}/`, e.g.:
```
scgpt_nadig_hepg2,f441b09df2c480895a24faefc507ddc2/
sclambda_nadig_jurkat,1cbccbaa94132884e1e1610b1d694564/
```

The MD5 hash is derived from the Hydra config name + CLI overrides (including `data.split_id`), so each fold gets a unique directory.

### Directory structure per run
```
{model}_{dataset},{hash}/
├── logs/
│   ├── {model}_val_metrics.json     # validation metrics (summary + raw)
│   ├── {model}_test_metrics.json    # test metrics (summary + raw)
│   └── {model}_degs/                # cached DEGs (reusable across folds)
├── {model}_ckpt/                    # scLAMBDA only: ckpt.pth
├── best_checkpoint.ckpt             # scGPT only: Lightning checkpoint
├── {model}_model.ckpt               # final model checkpoint
└── wandb_hydra_config_resolved.yaml # full resolved Hydra config
```

### How to parse metrics

Each `*_test_metrics.json` has this structure:
```json
{
  "summary": {
    "paper_relative_mse_top20_de": 0.676,
    "paper_phenocopy_auroc": 0.709,
    "paper_phenocopy_recall_at_10": 0.187,
    "paper_cosine_top20_de": 0.197,
    "cosine_similarity": 0.309,
    "mse": 0.701,
    ...
  },
  "raw": { ... per-perturbation metrics ... }
}
```

**Quick one-liner to extract test MSE across all folds for a model+dataset:**
```bash
for d in /hpc/projects/icd.fast.ops/multpert/gexp_pred_results/cross_modal_perturbation/sclambda_nadig_hepg2,*/logs/sclambda_test_metrics.json; do
  python -c "import json; m=json.load(open('$d')); print(m['summary']['paper_relative_mse_top20_de'])"
done
```

**Results are also logged to WandB** at:
- Project: `cross_modal_perturbation`
- Entity: `gpalla`
- URL: https://czi.wandb.io/gpalla/cross_modal_perturbation

---

## 2. Run Status

### Completed (40/50 runs)

| Model | Dataset | Folds | SLURM Job ID | Status |
|-------|---------|-------|-------------|--------|
| scGPT | nadig_hepg2 | 0-4 | 29179491 | 5/5 COMPLETED |
| scGPT | nadig_jurkat | 0-4 | 29181853 | 5/5 COMPLETED |
| scGPT | k562_essential_unfiltered | 0-4 | 29181854 | 5/5 COMPLETED |
| scGPT | rpe1_essential_unfiltered | 0-4 | 29181855 | 5/5 COMPLETED |
| scLAMBDA | nadig_hepg2 | 0-4 | 29203865 | 5/5 COMPLETED |
| scLAMBDA | nadig_jurkat | 0-4 | 29203866 | 5/5 COMPLETED |
| scLAMBDA | k562_essential_unfiltered | 0-4 | 29203867 | 5/5 COMPLETED |
| scLAMBDA | rpe1_essential_unfiltered | 0-4 | 29203869 | 5/5 COMPLETED |

### Failed (10/50 runs — all k562_gw, OOM)

| Model | Dataset | Folds | SLURM Job ID | Failure |
|-------|---------|-------|-------------|---------|
| scGPT | replogle_k562_gw | 0-4 | 29181856 | OOM killed (256GB RAM) |
| scLAMBDA | replogle_k562_gw | 0-4 | 29203868 | OOM killed (256GB RAM) |

**Root cause:** The k562 genome-wide dataset has ~2.5M cells and ~10k genes. Loading the full AnnData + creating pseudobulk/embeddings exceeds 256GB system RAM. This is a known issue (see LEARNINGS.md).

---

## 3. How to Rerun Failed k562_gw Jobs

### Option A: Request more memory (if available on cluster)

```bash
# scGPT k562_gw — request 512GB RAM
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --multirun --config-name scgpt_replogle_k562_gw \
  launcher=slurm hydra.launcher.mem_gb=512 \
  data.split_id=0,1,2,3,4 &

# scLAMBDA k562_gw — request 512GB RAM + PYTHONPATH
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --multirun --config-name sclambda_replogle_k562_gw \
  launcher=slurm hydra.launcher.mem_gb=512 \
  'hydra.launcher.setup=["source /hpc/mydata/giovanni.palla/venv/py312/bin/activate","export PYTHONPATH=/hpc/projects/icd.fast.ops/multpert/sclambda/repo:$PYTHONPATH"]' \
  data.split_id=0,1,2,3,4 &
```

### Option B: Reduce memory usage in code

For **scGPT**, the pseudobulk approach already limits memory. The bottleneck is loading the full AnnData. Possible fixes:
- Subsample cells before loading (e.g., keep max 500k cells)
- Load AnnData in backed mode and stream

For **scLAMBDA**, it loads all single cells into GPU memory. Possible fixes:
- Set `ctrl_size=5000` in the config (already set for k562_gw)
- Subsample training cells (e.g., max 200k)
- Add a `max_cells` parameter to `_prepare_sclambda_adata()` that randomly samples cells per perturbation

### Option C: Skip k562_gw

k562_gw is known to be intractable for several models in the benchmark (see LEARNINGS.md: "K562 genome-wide requires >256GB GPU memory"). The 4 other datasets provide sufficient coverage for the paper.

---

## Notes

- **Working directory:** `/hpc/mydata/giovanni.palla/repos/ops_multi_modal/.claude/worktrees/swift-oak-onxp`
- **Branch:** `worktree-swift-oak-onxp` (also pushed to `autoresearch/tabicl_multiview_nadig_jurkat-20260310`)
- **Editable install:** Ensure `pip install -e .` is run from the correct worktree before submitting SLURM jobs
- **scLAMBDA PYTHONPATH:** SLURM jobs need `export PYTHONPATH=/hpc/projects/icd.fast.ops/multpert/sclambda/repo:$PYTHONPATH` in the launcher setup
