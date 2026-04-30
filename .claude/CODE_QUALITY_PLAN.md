# Code Quality Cleanup Plan for ops_multi_modal

## Status
- [x] Phase 1: Remove SCVIModel and SCLDMModel
- [x] Phase 2: Auto-fix lint violations (ruff --fix) — 21 issues fixed
- [x] Phase 3: Manual lint fixes and dead code removal
- [ ] Phase 4: Remaining style issues (out of scope for now)

## Completed

### Phase 1 — Remove SCVIModel and SCLDMModel
Deleted 8 files (~1700 lines), edited 7 files, removed `scvi-tools` dependency.

### Phase 2 — Auto-fix lint violations
`ruff check --fix` resolved 21 issues: unsorted imports (I001), unused imports (F401),
redundant open modes (UP015), unsorted `__all__` (RUF022), `getattr` with constant (B009),
unused noqa (RUF100), useless object inheritance (UP004).

### Phase 3 — Manual fixes
- Fixed mutable default argument in `presage_evaluation_suite.py:500` (B006/B008)
- Removed dead `eval_only` branch in `train.py` (24 lines of unimplemented stub)
- Removed unused `Evaluator = ClassifierEvaluator` backward-compat alias from
  `evaluator.py` and `evaluation/__init__.py`

## Remaining (287 errors, all pre-existing style)
- **E501** (180): Line too long (>88 chars)
- **D102/D103/D101/D105** (75): Missing docstrings
- **UP006/UP045/UP007** (27): Legacy type annotations (`Tuple` → `tuple`, `Optional` → `X | None`)
- **E402** (4): Module-level import not at top (scripts with `sys.path` manipulation)
- **D417** (1): Undocumented parameter
