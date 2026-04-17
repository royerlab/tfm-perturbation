# Plan: Add scGPT as a Perturbation Prediction Baseline

## Context

The ops_multi_modal benchmark currently compares TabICL, PRESAGE, CatBoost, and non-parametric baselines for unseen perturbation expression prediction. To strengthen the paper, we add **scGPT** (Cui et al., Nature Methods 2024) — a transformer foundation model for single-cell biology — following the fine-tuning recipe described in the PRESAGE paper:

- Whole-human pretrained model, fine-tuned with **MSE loss** on pseudobulk control→perturbed prediction
- Perturbation token added for the target gene
- 20 epochs, batch_size=64, lr=1e-4, LR decay 0.9/epoch
- Genes not in scGPT's vocabulary imputed with training-set mean

scGPT does **not** use prior knowledge embeddings — it only sees the expression data, making it a complementary baseline to PRESAGE (which uses knowledge graphs) and TabICL (which uses external modality embeddings).

---

## Step 1: Install scGPT + download pretrained model

- `uv pip install scgpt` (or add to `pyproject.toml` as optional dep `scgpt = ["scgpt>=0.2.0"]`)
- Download the `whole_human` pretrained checkpoint to `/hpc/projects/icd.fast.ops/multpert/scgpt/whole_human/`
  - Contains: `model.pt`, `vocab.json`, `args.json` (model config)
- Verify import: `from scgpt.model import TransformerModel; from scgpt.tokenizer import GeneVocab`

## Step 2: Create `ScGPTModel` class

**File:** `src/ops_multi_modal/models/transcriptomics/scgpt.py` (~400-500 lines)

Follows the PRESAGEModel pattern (`src/ops_multi_modal/models/transcriptomics/presage.py`) but leaner — no knowledge graph, no pathway files.

### Classes to implement:

**`_ScGPTDataset(Dataset)`** — wraps pseudobulk data for scGPT input format
- Instantiate `_LocalScPerturbData` internally (from presage.py) to get pseudobulk `X` (delta expression), `perturb_keys`, `var_names`, `control_mean`
- Map dataset gene names → scGPT token IDs via `GeneVocab`
- Track `vocab_mask`: which dataset genes exist in scGPT vocabulary
- Store `control_expr`: raw control expression (for scGPT input)
- `__getitem__` returns: `{gene_ids, values, pert_flags, target_vocab}`

**`_ScGPTLitWrapper(pl.LightningModule)`** — thin Lightning wrapper
- `training_step`: forward scGPT, MSE loss on vocab genes only
- `configure_optimizers`: Adam(lr=1e-4) + StepLR(gamma=0.9, step_size=1)
- `validation_step`: same forward, log val/loss

**`ScGPTModel(BaseModel)`** — main model class
- Constructor params: `scgpt_checkpoint_path`, `scgpt_vocab_path`, standard split/data params, training hyperparams (batch_size=64, max_epochs=20, lr=1e-4, lr_decay=0.9)
- `fit()` method follows PRESAGEModel.fit() structure:
  1. `datamodule.setup()` → load AnnData
  2. Reuse `_prepare_adata_from_datamodule()` logic (normalize perturbation labels)
  3. Load fold splits from split JSON, apply `pct_train` subsampling
  4. Build `_ScGPTDataset` for train/val/test (delegates pseudobulk to `_LocalScPerturbData`)
  5. Load scGPT pretrained model from checkpoint
  6. Train with `pl.Trainer(max_epochs=20, ...)`
  7. Restore best checkpoint (by val/loss)
  8. Evaluate using `_build_presage_evaluator` (reused from tabicl_multiview.py, same as nonparametric_baselines.py)
  9. Return standard dict: `{presage_val_metrics, presage_test_metrics, ...}`

- `_predict_matrix()`: scGPT predicts vocab genes → expand to full gene space by imputing non-vocab genes with training-set mean delta expression
- `_load_scgpt_model()`: loads TransformerModel with correct hyperparams from `args.json` in checkpoint dir

### Key code reuse:
- **Pseudobulk construction**: delegate to `_LocalScPerturbData` (from `presage.py`)
- **Evaluation**: import `_build_presage_evaluator`, `_build_rna_logfc_adata`, `_normalize_labels`, `_to_json_safe`, `_validate_split_disjointness` from `tabicl_multiview.py` (same pattern as `nonparametric_baselines.py`)
- **Split loading**: `load_split_json` from `ops_multi_modal.utils`
- **Label normalization**: `normalize_perturbation_label` from `ops_multi_modal.utils`

### Key reference files to read before implementing:
- `src/ops_multi_modal/models/transcriptomics/presage.py` — primary template (PRESAGEModel class, `_LocalScPerturbData` pseudobulk construction, `_PresageLitWrapper`, `fit()` structure, `_predict_matrix()`)
- `src/ops_multi_modal/models/transcriptomics/nonparametric_baselines.py` — shows how to reuse `_build_presage_evaluator` and `_build_rna_logfc_adata` from tabicl_multiview.py
- `src/ops_multi_modal/models/transcriptomics/tabicl_multiview.py` — contains shared helpers: `_build_presage_evaluator` (line 865), `_build_rna_logfc_adata` (line 716), `_normalize_labels`, `_to_json_safe`, `_validate_split_disjointness`
- `src/ops_multi_modal/models/base.py` — BaseModel interface with `_log_metrics()`, `_build_metric_log_payload()` helpers
- `src/ops_multi_modal/evaluation/__init__.py` — `PresageEvaluatorWrapper`, `compute_or_load_presage_degs`
- `experiments/scripts/train.py` — training entrypoint, calls `model.fit()`

## Step 3: Register model

**File:** `src/ops_multi_modal/models/transcriptomics/__init__.py`

Add try/except block:
```python
try:
    from ops_multi_modal.models.transcriptomics.scgpt import ScGPTModel  # noqa: F401
    __all__.append("ScGPTModel")
except ImportError:
    pass
```

## Step 4: Hydra configs

### Base model config
**File:** `experiments/configs/model/transcriptomics/scgpt/base.yaml`
```yaml
_target_: ops_multi_modal.models.transcriptomics.scgpt.ScGPTModel
modality: transcriptomics
scgpt_checkpoint_path: /hpc/projects/icd.fast.ops/multpert/scgpt/whole_human
scgpt_vocab_path: /hpc/projects/icd.fast.ops/multpert/scgpt/whole_human/vocab.json
split_json_path: ${data.split_json_path}
split_id: ${data.split_id}
control_label: ${data.control_label}
perturbation_key: ${data.perturbation_key}
batch_size: 64
max_epochs: 20
learning_rate: 1e-4
lr_decay: 0.9
degs_cache_dir: ${data.degs_cache_dir}
use_pseudobulk: true
```

### Per-dataset model configs (5 files)
**Files:** `experiments/configs/model/transcriptomics/scgpt/{nadig_hepg2,nadig_jurkat,replogle_k562_essential_unfiltered,replogle_k562_gw,replogle_rpe1_essential_unfiltered}.yaml`

Each just inherits base:
```yaml
defaults:
  - /model/transcriptomics/scgpt/base@_here_
```
(k562_gw may need `batch_size: 32` for memory)

### Top-level experiment configs (5 files)
**Files:** `experiments/configs/scgpt_{dataset}.yaml`

Example `scgpt_nadig_jurkat.yaml`:
```yaml
defaults:
  - data: transcriptomics/presage/nadig_jurkat
  - model: transcriptomics/scgpt/nadig_jurkat
  - datamodule: presage
  - logger: presage_wandb
  - launcher: default
  - _self_
seed: 42
mode: train_and_eval
```

## Step 5: Update plotting constants

**File:** `src/ops_multi_modal/plotting.py`

Add scGPT to display mappings:
```python
MODEL_DISPLAY["ScGPTModel"] = "scGPT"
MODEL_DISPLAY["ScGPT"] = "scGPT"
MODEL_ORDER.insert(4, "scGPT")  # after PRESAGE, before TabICL
MODEL_PALETTE["scGPT"] = "#e78ac3"  # pink, distinct from existing colors
```

## Step 6: Verify end-to-end

1. Test locally on smallest dataset (nadig_hepg2, single fold):
   ```bash
   python experiments/scripts/train.py --config-name scgpt_nadig_hepg2 data.split_id=0
   ```
2. Check WandB for `test/paper_*` metrics
3. Launch full sweep (5 datasets × 5 folds = 25 jobs):
   ```bash
   for cfg in scgpt_nadig_hepg2 scgpt_nadig_jurkat \
              scgpt_replogle_k562_essential_unfiltered \
              scgpt_replogle_rpe1_essential_unfiltered; do
     python experiments/scripts/train.py --multirun --config-name $cfg \
       launcher=slurm data.split_id=0,1,2,3,4
   done
   # k562_gw needs more memory
   python experiments/scripts/train.py --multirun --config-name scgpt_replogle_k562_gw \
     launcher=slurm hydra.launcher.mem_gb=256 data.split_id=0,1,2,3,4
   ```

---

## Files to create/modify

| Action | File |
|--------|------|
| **Create** | `src/ops_multi_modal/models/transcriptomics/scgpt.py` |
| **Edit** | `src/ops_multi_modal/models/transcriptomics/__init__.py` |
| **Edit** | `src/ops_multi_modal/plotting.py` |
| **Create** | `experiments/configs/model/transcriptomics/scgpt/base.yaml` |
| **Create** | `experiments/configs/model/transcriptomics/scgpt/nadig_hepg2.yaml` |
| **Create** | `experiments/configs/model/transcriptomics/scgpt/nadig_jurkat.yaml` |
| **Create** | `experiments/configs/model/transcriptomics/scgpt/replogle_k562_essential_unfiltered.yaml` |
| **Create** | `experiments/configs/model/transcriptomics/scgpt/replogle_k562_gw.yaml` |
| **Create** | `experiments/configs/model/transcriptomics/scgpt/replogle_rpe1_essential_unfiltered.yaml` |
| **Create** | `experiments/configs/scgpt_nadig_hepg2.yaml` |
| **Create** | `experiments/configs/scgpt_nadig_jurkat.yaml` |
| **Create** | `experiments/configs/scgpt_replogle_k562_essential_unfiltered.yaml` |
| **Create** | `experiments/configs/scgpt_replogle_k562_gw.yaml` |
| **Create** | `experiments/configs/scgpt_replogle_rpe1_essential_unfiltered.yaml` |
| **Edit** | `pyproject.toml` (optional scgpt dep) |
