# PLANS

## TabICLFineTunedModel — ContextTuner Integration in ops_multi_modal

### Context

TabICLMultiviewModel currently runs frozen in-context learning inference (TabICLRegressor) on each Y PCA component sequentially — 128 independent fits. We want a new **standalone** model class that fine-tunes learnable context tokens (ContextTuner from the tabicl repo) per fold, batching all 128 PCA components along the B dimension in a single forward pass. This should improve predictions on small datasets (~100-200 perturbations) and enable KL regularization.

### Architecture

**Standalone class inheriting from BaseModel** (not from TabICLMultiviewModel). Reuses module-level helper functions from `tabicl_multiview.py` via imports, but has its own `__init__`, `fit()`, and `_fit_single_modality()`. This keeps the two models independent and allows TabICLMultiviewModel to eventually be refactored to use this pattern.

**Batching trick**: Stack all `n_pcs` (≤128) PCA components as the batch dimension. X is the same across PCs (expanded), y_train differs per PC. One forward pass processes everything. The shared `context_tokens` parameter `(p, 512)` is naturally expanded to `(B, p, 512)` — tokens are shared across all PCs.

**Note**: `col_target_aware=True` means stages 1-2 (col_embedder, row_interactor) depend on y_train, so R differs per PC. We cannot cache R but batching handles this automatically.

### Files to Create

#### 1. `src/ops_multi_modal/models/transcriptomics/tabicl_finetuned.py`

**Imports** — reuse these module-level helpers from `tabicl_multiview`:
- `_normalize_labels`, `_split_labels_for_modality`, `_build_pickle_modality_table`
- `_build_rna_logfc_adata`, `_validate_split_disjointness`, `_validate_eval_payload`
- `_resolve_eval_aux_files`, `_to_json_safe`
- `_fuse_equal_weight_split`, `_fuse_uncertainty_weighted_split`, `_learn_modality_uncertainty_calibration`

From `tabicl.tuning`: `ContextTuner`

```python
class TabICLFineTunedModel(BaseModel):
    def __init__(self, *, modality, split_json_path, split_id, control_label,
                 perturbation_key, batch_key, x_pca_n_components, y_pca_n_components,
                 scale_representation, scale_genes, fusion_weighting_mode,
                 uncertainty_weight_epsilon, modality_pickle_paths,
                 tabicl_regressor,  # for checkpoint_version, model_path
                 presage_data_root, degs_cache_dir,
                 # Fine-tuning specific:
                 n_context_tokens=32, n_steps=200, tuning_lr=0.01,
                 context_fraction=0.8, kl_weight=0.0, use_context_only=False,
                 tuning_device=None,
                 # train.py compat:
                 batch_size=128, max_epochs=1, accelerator="auto", devices="auto",
                 log_raw_eval_metrics=False, log_progress_every_components=10,
                 log_timing=True, log_device_info=True, strict_split_checks=True,
                 **kwargs):
        super().__init__(modality=modality)
        # Store all params (same pattern as TabICLMultiviewModel)
        # + store fine-tuning params
```

**`_fit_single_modality()`** — the core difference from the parent. Same preprocessing, but ContextTuner training instead of sequential TabICLRegressor:

1. **Preprocessing** (same as multiview): filter splits, stack X/Y, fit scalers + PCA, zero-pad X inline (no separate helper needed — just `np.pad` directly)
2. **Create ContextTuner**: `ContextTuner.from_pretrained(task="regression", n_context_tokens=..., checkpoint_version=..., device=...)`
3. **Training loop** (`n_steps` iterations):
   - Random context/query split of training perturbations
   - `X_batch`: `(n_pcs, ctx+qry, 128)` — same X expanded across PCs
   - Random feature permutation of X each step (training augmentation)
   - `y_ctx`: `(n_pcs, ctx_size)` — each row is one PC's targets
   - `tuner(X_batch, y_train=y_ctx)` → `(n_pcs, qry_size, 999)`
   - Pinball loss + optional KL loss (use ContextTuner static methods)
   - AdamW on `context_tokens` only
4. **Prediction** for val/test:
   - All train perturbations as context, query split as test
   - `mean = quantiles.mean(dim=-1)`, `variance = quantiles.var(dim=-1)`
   - Inverse PCA + scaler back to gene space
5. **Return** same dict format (split_tables with perturbations, predictions, variance, true_values)

**`fit()`** — same structure as TabICLMultiviewModel.fit():
- Setup datamodule, load splits, load AnnData, build logFC
- Loop over modalities → `_fit_single_modality()` per modality
- Fusion (equal-weight or uncertainty-weighted)
- PRESAGE evaluation, logging, artifact saving
- Import all the fusion/eval/validation helpers from tabicl_multiview module

**Stub methods** (same as TabICLMultiviewModel):
- `forward()`, `get_representation()`, `compute_loss()` — pass-through/no-op
- `save_checkpoint()`, `load_checkpoint()` — JSON-based

#### 2. `experiments/configs/model/transcriptomics/tabicl_finetuned.yaml`

Same as `tabicl_multiview.yaml` with:
- `_target_: ops_multi_modal.models.transcriptomics.tabicl_finetuned.TabICLFineTunedModel`
- Additional fine-tuning params: `n_context_tokens: 32`, `n_steps: 200`, `tuning_lr: 0.01`, `context_fraction: 0.8`, `kl_weight: 0.0`, `use_context_only: false`, `tuning_device: null`
- Same modality_pickle_paths, PRESAGE resources, PCA settings, tabicl_regressor config (needed for checkpoint_version)

#### 3. `experiments/configs/tabicl_finetuned_cellxstate.yaml`

```yaml
defaults:
  - data: transcriptomics/presage/cellxstate
  - model: transcriptomics/tabicl_finetuned
  - datamodule: presage
  - logger: tabicl_wandb
  - launcher: default
  - _self_
seed: 42
mode: train_and_eval
```

### Key Design Decisions

| Decision | Rationale |
|---|---|
| Standalone class (BaseModel) | User preference; keeps models independent; eventual refactoring path |
| Batch n_pcs along B dim | Single forward pass for all PCs; GPU parallelism; shared context tokens |
| Import helpers from tabicl_multiview | Reuse module-level functions (fusion, eval, data loading) without inheritance |
| Fresh ContextTuner per modality | Each modality has different feature space; context tokens are modality-specific |
| Custom training loop (not `ContextTuner.fit()`) | Need batched multi-PC handling that `fit()` doesn't support |
| Variance from quantile spread | `out.var(dim=-1)` over 999 quantile predictions gives natural uncertainty estimate |
| Inline X padding | Just a 3-line `np.pad` call, no separate function needed |
| Random feature permutation | Training augmentation; makes context tokens robust to feature ordering |

### Memory Estimate

B=128, T=200, H=128, d_model=512, 12 ICL layers, 8 heads:
- Peak ~2-4 GB GPU memory (well within single GPU)
- If tight: reduce `y_pca_n_components` or chunk PCs in mini-batches

### Verification

1. Single-modality smoke test:
```bash
/hpc/mydata/giovanni.palla/venv/py312/bin/python experiments/scripts/train.py \
  --config-name tabicl_finetuned_cellxstate \
  model.n_steps=5 model.n_context_tokens=4 model.y_pca_n_components=4 \
  'model.modality_pickle_paths={genept_ada: /hpc/projects/icd.fast.ops/multpert/presage/cache/other_embeddings/GenePT_ada.pkl}'
```
2. Full run: `python experiments/scripts/train.py --config-name tabicl_finetuned_cellxstate`
3. Compare PRESAGE metrics against `tabicl_multiview_cellxstate` baseline
4. Verify KL regularization: run with `kl_weight=0.3`, confirm kl loss component appears in logs

### Critical Files

- **New**: `src/ops_multi_modal/models/transcriptomics/tabicl_finetuned.py`
- **New**: `experiments/configs/model/transcriptomics/tabicl_finetuned.yaml`
- **New**: `experiments/configs/tabicl_finetuned_cellxstate.yaml`
- **Reference**: `src/ops_multi_modal/models/transcriptomics/tabicl_multiview.py` (import helpers, mirror structure)
- **Reference**: `src/ops_multi_modal/models/base.py` (BaseModel interface)
- **Reference**: `tabicl/src/tabicl/tuning/context_tuner.py` (ContextTuner API)
- **Reference**: `experiments/scripts/train.py` (entrypoint — calls model.fit(), model.save_checkpoint())
