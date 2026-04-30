# Comparison: PRESAGE `evaluator.py` vs ops_multi_modal vendored evaluation

## Context
The original PRESAGE evaluator (`PRESAGE/src/evaluator.py`) was vendored into `ops_multi_modal/src/ops_multi_modal/evaluation/` and split into three files:
- `presage_metrics_utils.py` — utility functions/classes (sphering, covariance, etc.)
- `presage_evaluation_suite.py` — `EvaluationSuite` class
- `presage_paper_evaluator.py` — `Evaluator` class (renamed `PresagePaperEvaluator`)

## Inconsistencies Found

### 1. BUG FIX: `_take_topk_union_degs()` — iterates different data source
- **Original** (`evaluator.py:398-417`): iterates over `self.results` (DEG-filtered DataFrames) and uses direct indexing `result.loc["tgt"][deg_union]`
- **Vendored** (`presage_evaluation_suite.py:207-223`): iterates over `self.unfiltered_results` and uses `uf_result.loc["tgt"].reindex(deg_union, fill_value=0.0)`

**Impact**: In the original, if a gene in `deg_union` (from one perturbation) is not in another perturbation's DEG-filtered result, it would **KeyError**. The vendored version uses unfiltered results + `reindex` with `fill_value=0.0`, preventing this crash and correctly filling missing genes with 0. This changes the values in `self.ranked_truth_union` and `self.ranked_pred_union`, which affects: `avg_normalized_mse_topk_unionde`, `norm_normalized_mse_topk_unionde`, `norm_error_unionde`, `norm_rel_error_unionde`, `avg_pearson_topk_unionde`, `avg_cossim_topk_unionde`, `avg_cossim_topk_unionde_ntcmean`.

### 2. BUG FIX: `evaluate()` validation path — wrong positional arguments
- **Original** (`evaluator.py:1537-1547`): passes `self.perturbation_cluster_file` where `geneset_file` should go, and `self.only_embedding` (a bool) where `perturbation_cluster_file` should go
- **Vendored** (`presage_paper_evaluator.py:364-375`): passes `self.geneset_file` then `self.perturbation_cluster_file` correctly

**Impact**: In the original, during validation runs, `EvaluationSuite.geneset_file` is incorrectly set to the perturbation cluster file path, and `perturbation_cluster_file` is set to a boolean. The virtual_screen function would try to open the wrong file.

### 3. BUG FIX: `norm_rel_error_unionde()` — wrong condition for division
- **Original** (`evaluator.py:543`): `if pred_norm > 0: abs_error /= tgt_norm`
- **Vendored** (`presage_evaluation_suite.py:324`): `if tgt_norm > 0: abs_error /= tgt_norm`

**Impact**: The original checks `pred_norm > 0` but divides by `tgt_norm`. If `pred_norm == 0` but `tgt_norm != 0`, no normalization occurs (wrong). If `tgt_norm == 0` but `pred_norm != 0`, division would happen and produce inf/nan (wrong). The vendored version correctly guards the denominator.

### 4. BUG FIX: `__call__()` — phenocopy condition string mismatch
- **Original** (`evaluator.py:298`): `if eval == "geom/phenocopy_virtual_screen":` — but the dict key is `"phenocopy/phenocopy_virtual_screen"`, so this condition **never matches**
- **Vendored** (`presage_evaluation_suite.py:134`): `if eval_name == "phenocopy/phenocopy_virtual_screen":` — correctly matches

**Impact**: In the original, `phenocopy_virtual_screen()` is called once per `k_geom` value (7 times) via the `else` branch, with `k` passed as the `metric` parameter (which is unused). The vendored version correctly calls it only once. Results are identical since the function is deterministic and ignores `metric`, but the original wastes compute.

### 5. ROBUSTNESS: `pert_mean` computation — sparse matrix handling
- **Original** (`evaluator.py:1164`): `np.mean(self.single_cells[...].X, axis=0)`
- **Vendored** (`presage_paper_evaluator.py:69`): `np.asarray(np.mean(self.single_cells[...].X, axis=0)).reshape(-1)`

**Impact**: If `X` is a sparse matrix, `np.mean()` returns a `(1, n_genes)` matrix. Without `.reshape(-1)`, `np.array()` of these would be 3D, breaking downstream code. The vendored version ensures 1D arrays.

### 6. ROBUSTNESS: cluster MSE normalization — NaN guard
- **Original** (`evaluator.py:1323-1330`): divides `v / norm` without checking if `norm` is valid; only handles `met == "mse"` and `met == "mse_unionde"` cases
- **Vendored** (`presage_paper_evaluator.py:192-207`): adds `else: norm = np.nan` for unrecognized MSE metrics and `if np.isfinite(norm):` guard before division

### 7. ROBUSTNESS: `load_replogle_gene_sets()` — missing file handling
- **Original** (`evaluator.py:1682-1698`): assumes file exists, crashes with `FileNotFoundError` if missing
- **Vendored** (`presage_metrics_utils.py:250-263`): checks `os.path.isfile()` first, returns empty DataFrame if missing

### 8. ROBUSTNESS: cluster file cross-reference
- **Original** (`evaluator.py:1272`): always references `p_clusts["perturbations_with_effect"]` inside cluster loop even if ncells file wasn't provided
- **Vendored** (`presage_paper_evaluator.py:121,154`): adds `has_effect_subset` flag, only cross-references when effect prediction was actually computed

## Safe Cleanups (no behavioral change)
- Added `_require_cupy()` guard in GPU code paths (prevents cryptic `NameError: cp` at runtime)
- Removed unused variables (`xp` in normalize/recolor, `pc_ntc`, `nsignificant`, etc.)
- Removed debug `print()` statements
- Renamed `eval` variable to `eval_name` (avoids shadowing builtin)
- Renamed `nperturbations_tested` to `n_valid_perturbations` in `similarity_knn`

---

# Audit: Remaining Bugs, Dead Code & Inconsistencies (2026-02-26)

Standalone review of the vendored `evaluation/` module as-is.

## 1. BUGS / POTENTIAL BUGS

### A. Variable shadowing — `presage_metrics_utils.py:183`
`get_null_distribution_each_n()` receives `ncells` (line 162), computes `uniq_ncells = np.unique(ncells)` (line 172), then **overwrites** `ncells` inside the loop (line 183: `ncells = np.array([n for _ in range(nrep)])`). Works by accident because `uniq_ncells` is precomputed, but will silently break on refactoring.

### B. Potential NaN from sqrt of negative — `presage_metrics_utils.py:199-200`
`compute_squared_l2_norm()` computes `biased_l2_norm**2 - (1/ncells) * trace_covariance`, which can go negative for small sample sizes. `np.sqrt()` on a negative silently returns NaN — no guard/clipping.

### C. `train_splits=np.array` default — `presage_paper_evaluator.py:38`
Default value is the **class** `np.array` (not a type annotation, not an instance). Calling `PresagePaperEvaluator()` without `train_splits` passes the class object, causing downstream failures.

## 2. DEAD CODE

### A. `run_sphering_transform()` — `presage_metrics_utils.py:127-159`
Imported in `presage_paper_evaluator.py` and re-exported in `__all__`, but never called anywhere in the codebase.

### B. `pred_pca` / `pred_normalizer` not persisted — `presage_evaluation_suite.py:474-479`
Created locally to transform `pred`, but never saved to `self`. Only `self.pca` / `self.sphering_transform` (target transforms) are stored. Asymmetric with target handling.

### C. `self.train_pert_labels` — `presage_evaluation_suite.py:455`
Assigned but never read anywhere.

### D. Unused parameters explicitly deleted
- `presage_evaluation_suite.py:502`: `metric` in `phenocopy_virtual_screen()` — deleted on entry
- `presage_evaluation_suite.py:635`: `n_pcs`, `n_neighbors`, `resolution` in `virtual_screen()` — all deleted on entry

### E. `ClassifierEvaluator` / `Evaluator` — `evaluator.py`
Exported from `__init__.py` but never imported anywhere else in the codebase.

### F. Unused imports — `presage_paper_evaluator.py:17-29`
Imported from `presage_metrics_utils` only to re-export in `__all__`, never used in the file: `SpheringTransform`, `_require_cupy`, `empirical_covariance`, `oas_covariance`, `resource_path`, `run_sphering_transform`, `sphering_transform`, `get_virtual_screen_scores`, `load_replogle_gene_sets`.

### G. Unused variable — `presage_metrics_utils.py:151`
`features = adata.obsm[embedding_key]` assigned then discarded — line 154 reads `adata.obsm[embedding_key]` again directly.

## 3. INCONSISTENCIES / CODE SMELLS

### A. `"None"` string defaults instead of `None`
- `presage_evaluation_suite.py:39-40`
- `presage_evaluator.py:46-48`
- `presage_paper_evaluator.py:43-45`

Checked via `os.path.isfile(...)` (returns `False` for `"None"`), so it works — but anti-pattern vs `Optional[str] = None`.

### B. Redundant `str()` conversion — `presage_evaluator.py:56`
`dataset=str(dataset)` where `dataset` is already `str`. The `seed=str(seed)` on line 57 is intentional (int to str for cache keys).

### C. Type annotation issues — `presage_evaluation_suite.py`
- Line 1: `# mypy: ignore-errors` — blanket suppression
- Line 35-36: `np.array` instead of `np.ndarray`
- Line 38: `Tuple[int]` instead of `Tuple[int, ...]`
- Line 500: `mads: [int]` — invalid annotation (list literal instead of `List[int]`)
- Line 570: `similarity_knn()` annotated `-> float` but returns `dict[str, float]`

### D. `compute_or_load_presage_degs_pseudobulk` not exported
Defined in `presage_degs.py:76`, imported by `scripts/precompute_perturb_multimodal_presage_degs.py:18`, but not in `__init__.py.__all__`.

### E. Hardcoded `./cache` — `presage_paper_evaluator.py:257-258`
`os.makedirs("cache", exist_ok=True)` uses CWD-relative path, could write cache in unexpected locations.

## Summary

| Severity | Count | Key items |
|----------|-------|-----------|
| Bug | 3 | Variable shadowing, NaN from sqrt, `np.array` class as default |
| Dead code | 7 | Unused function, variables, imports, exports |
| Code smell | 5 | `"None"` defaults, type annotations, hardcoded cache path |
