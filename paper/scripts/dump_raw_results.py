"""Dump raw per-fold/per-seed results from cluster result dirs into CSVs
under ``paper/tables/raw/``.

Every paper table and figure is sourced from JSON files under
``/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/{project}/{run},{hash}/``.
This script walks each project and emits a tidy CSV so the raw data lives
in the repo (W&B-independent).

Outputs (under ``paper/tables/raw/``):

  pseudobulk_perturbseq_raw.csv      - 8 models x 5 datasets x 5 folds, Perturb-seq features
  pseudobulk_multimodal_raw.csv      - same with multi-modal features
  pct_train_sweep_raw.csv            - 4 models x 5 datasets x 5 folds x {0.25,0.5,0.75,1.0}
  cd4_gw_raw.csv                     - pooled CD4 GW (7 models x 2 donors x 5 folds)
  cd4_gw_destats_raw.csv             - DE-stats variant (older D1 only)
  zscape_raw.csv                     - 5 models x 5 timepoint-holdout folds
  supportset_ablation_raw.csv        - 2 TFMs x 3 datasets x 2 strategies x 4 pct x 5 folds
  geometry_ablation_raw.csv          - 2 TFMs x 3 datasets x 6 decompositions x 5 folds
  probe_tfm_representations_raw.csv  - probe scores per (backend, dataset, fold, rep, task, split)
  cell_eval_openproblems_raw.csv     - 2k HVG cell-eval (OT + NN)
  cell_eval_hvg5k_raw.csv            - 5k HVG cell-eval (OT + NN)
  context_sweep_raw.csv              - cell-eval at varying context fractions
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterable

RESULTS_BASE = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results")
OUT_DIR = Path(__file__).resolve().parent.parent / "tables" / "raw"


# ── helpers ──────────────────────────────────────────────────────────────────


def parse_yaml_keys(yaml_path: Path, keys: Iterable[str]) -> dict[str, str]:
    """Cheap YAML scrape — read top-level scalar keys without loading PyYAML."""
    targets = dict.fromkeys(keys)
    if not yaml_path.exists():
        return targets
    with open(yaml_path) as f:
        for line in f:
            stripped = line.lstrip()
            for k in targets:
                if targets[k] is not None:
                    continue
                pat = re.compile(rf"^{re.escape(k)}:\s*(.+)$")
                m = pat.match(stripped)
                if m:
                    targets[k] = m.group(1).strip()
    return targets


def load_metrics(run_dir: Path, json_name: str) -> dict | None:
    p = run_dir / "logs" / json_name
    if not p.exists():
        return None
    try:
        with open(p) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    return data.get("summary", data)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    if not rows:
        print(f"  [skip] {path.name}: 0 rows")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"  wrote {path.name} ({len(rows)} rows)")


# Standard metric columns shared by all gene-expression eval tables
PAPER_METRICS = [
    "paper_relative_mse_top20_de",
    "paper_cosine_top20_de",
    "paper_phenocopy_auroc",
    "paper_phenocopy_recall_at_10",
    "paper_relative_mse_top20_unionde",
    "paper_cosine_top20_unionde",
    "paper_relative_mse_top200_de",
    "paper_cosine_top200_de",
    "paper_relative_mse_top200_unionde",
    "paper_cosine_top200_unionde",
    "paper_geom_knn_recall_at_10",
    "paper_geom_knn_auroc",
]

PSEUDOBULK_DATASETS = [
    "nadig_hepg2",
    "nadig_jurkat",
    "replogle_k562_essential_unfiltered",
    "replogle_k562_gw",
    "replogle_rpe1_essential_unfiltered",
]


# ── pseudobulk (perturbseq features) ────────────────────────────────────────


def dump_pseudobulk_perturbseq() -> None:
    """Pseudobulk results for each model, Perturb-seq features only.

    Sources:
      - Mean Baseline / Bootstrap → mean-bootstrap-presage-perturbseq/
      - CatBoost (perturbseq variant) → catboost_topmodalities/, ``catboost_topmod_*_perturbseq``
      - PRESAGE → presage_reproducible_perturbseq/
      - TabICL / TabPFN → tabicl-presage-perturb-seq/
      - scGPT / scLAMBDA → inline records in make_pseudobulk_boxplots.py
        (these were run via the older `cross_modal_perturbation` project and
        committed as hardcoded floats; we replicate them here verbatim).
    """
    # Mirror MODEL_SOURCES from make_pseudobulk_boxplots.py — accept both
    # `_perturbseq` and non-`_perturbseq` dataset suffixes so CatBoost (which
    # only has non-suffixed dirs in catboost_topmodalities/) is captured along
    # with PRESAGE/TabICL/TabPFN (which use `_perturbseq` configs).
    sources = {
        "Mean Baseline": (
            RESULTS_BASE / "mean-bootstrap-presage-perturbseq",
            "mean_baseline_",
            "meanbaselinemodel_test_metrics.json",
        ),
        "Bootstrap": (
            RESULTS_BASE / "mean-bootstrap-presage-perturbseq",
            "bootstrap_error_",
            "bootstraperrormodel_test_metrics.json",
        ),
        "CatBoost": (
            RESULTS_BASE / "catboost_topmodalities",
            "catboost_topmod_",
            "catboost_multiview_test_metrics.json",
        ),
        "PRESAGE": (
            RESULTS_BASE / "presage_reproducible_perturbseq",
            "presage_",
            "presage_test_metrics.json",
        ),
        "TabICL": (
            RESULTS_BASE / "tabicl-presage-perturb-seq",
            "tabicl_multiview_",
            "tabicl_multiview_test_metrics.json",
        ),
        "TabPFN": (
            RESULTS_BASE / "tabicl-presage-perturb-seq",
            "tabpfn_multiview_",
            "tabicl_multiview_test_metrics.json",
        ),
    }
    aliases = {
        "k562_essential": "replogle_k562_essential_unfiltered",
        "k562_gw": "replogle_k562_gw",
        "rpe1_essential": "replogle_rpe1_essential_unfiltered",
    }
    rows = []
    for model, (base, prefix, jname) in sources.items():
        if not base.exists():
            continue
        for run_dir in sorted(base.iterdir()):
            if not run_dir.is_dir():
                continue
            stem = run_dir.name.split(",")[0]
            if not stem.startswith(prefix):
                continue
            tail = stem[len(prefix) :].removesuffix("_perturbseq")
            ds = aliases.get(tail, tail)
            if ds not in PSEUDOBULK_DATASETS:
                continue
            cfg = parse_yaml_keys(
                run_dir / "wandb_hydra_config_resolved.yaml", ["split_id"]
            )
            m = load_metrics(run_dir, jname)
            if m is None:
                continue
            rows.append(
                {
                    "model": model,
                    "dataset": ds,
                    "fold": cfg["split_id"],
                    "run_dir": run_dir.name,
                    **{k: m.get(k) for k in PAPER_METRICS},
                }
            )

    # scGPT / scLAMBDA: hardcoded records in make_pseudobulk_boxplots.py.
    # Import them in-process so this script remains the single source of truth
    # without copy-pasting 50 dicts.
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "_make_boxplots", Path(__file__).parent / "make_pseudobulk_boxplots.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for r in getattr(mod, "SCGPT_SCLAMBDA_RECORDS", []):
            rec = {
                "model": r["model_label"],
                "dataset": r["dataset"],
                "fold": r["fold"],
                "run_dir": "(inline_record_in_make_pseudobulk_boxplots.py)",
            }
            for k in PAPER_METRICS:
                rec[k] = r.get(k, "")
            rows.append(rec)
    except Exception as e:
        print(f"  [warn] failed to import scGPT/scLAMBDA inline records: {e}")

    write_csv(
        OUT_DIR / "pseudobulk_perturbseq_raw.csv",
        rows,
        ["model", "dataset", "fold", "run_dir", *PAPER_METRICS],
    )


# ── pseudobulk (multi-modal features) ───────────────────────────────────────


def dump_pseudobulk_multimodal() -> None:
    """Multi-modal sources, mirroring MULTIMODAL_SOURCES in
    make_pseudobulk_boxplots.py. Mean / Bootstrap baselines are shared across
    perturbseq and multimodal tables and live in the perturbseq dir.
    """
    sources = {
        "Mean Baseline": (
            RESULTS_BASE / "mean-bootstrap-presage-perturbseq",
            "mean_baseline_",
            "meanbaselinemodel_test_metrics.json",
        ),
        "Bootstrap": (
            RESULTS_BASE / "mean-bootstrap-presage-perturbseq",
            "bootstrap_error_",
            "bootstraperrormodel_test_metrics.json",
        ),
        "CatBoost": (
            RESULTS_BASE / "catboost_topmodalities",
            "catboost_topmod_",
            "catboost_multiview_test_metrics.json",
        ),
        "PRESAGE": (
            RESULTS_BASE / "presage_reproducible5",
            "presage_",
            "presage_test_metrics.json",
        ),
        "TabICL": (
            RESULTS_BASE / "tabicl_best_recipes",
            "tabicl_multiview_",
            "tabicl_multiview_test_metrics.json",
        ),
        "TabPFN": (
            RESULTS_BASE / "presage_final",
            "tabpfn_multiview_",
            "tabicl_multiview_test_metrics.json",
        ),
    }
    aliases = {
        "k562_essential": "replogle_k562_essential_unfiltered",
        "k562_gw": "replogle_k562_gw",
        "rpe1_essential": "replogle_rpe1_essential_unfiltered",
    }
    rows = []
    for model, (base, prefix, jname) in sources.items():
        if not base.exists():
            continue
        for run_dir in sorted(base.iterdir()):
            if not run_dir.is_dir():
                continue
            stem = run_dir.name.split(",")[0]
            if not stem.startswith(prefix):
                continue
            tail = stem[len(prefix) :].removesuffix("_perturbseq")
            ds = aliases.get(tail, tail)
            if ds not in PSEUDOBULK_DATASETS:
                continue
            cfg = parse_yaml_keys(
                run_dir / "wandb_hydra_config_resolved.yaml", ["split_id"]
            )
            m = load_metrics(run_dir, jname)
            if m is None:
                continue
            rows.append(
                {
                    "model": model,
                    "dataset": ds,
                    "fold": cfg["split_id"],
                    "run_dir": run_dir.name,
                    **{k: m.get(k) for k in PAPER_METRICS},
                }
            )
    write_csv(
        OUT_DIR / "pseudobulk_multimodal_raw.csv",
        rows,
        ["model", "dataset", "fold", "run_dir", *PAPER_METRICS],
    )


# ── pct_train sweep (Figure 5) ───────────────────────────────────────────────


def dump_pct_train_sweep() -> None:
    sweep = RESULTS_BASE / "pct_train_sweep"
    final = RESULTS_BASE / "presage_final"
    sweep_map = {
        "tabicl_multiview": ("TabICL", "tabicl_multiview_test_metrics.json"),
        "tabpfn_multiview": ("TabPFN", "tabicl_multiview_test_metrics.json"),
        "presage": ("PRESAGE", "presage_test_metrics.json"),
        "catboost_topmod": ("CatBoost", "catboost_multiview_test_metrics.json"),
    }
    aliases = {
        "k562_essential": "replogle_k562_essential_unfiltered",
        "k562_gw": "replogle_k562_gw",
        "rpe1_essential": "replogle_rpe1_essential_unfiltered",
    }

    def norm(name: str) -> str:
        return aliases.get(name, name)

    def collect(base: Path, fixed_pct: float | None = None) -> list[dict]:
        rs: list[dict] = []
        for d in sorted(base.iterdir()):
            if not d.is_dir() or d.name.startswith("2026"):
                continue
            stem = d.name.split(",")[0]
            model = jname = None
            for pref, (mm, jn) in sweep_map.items():
                if stem.startswith(pref):
                    model, jname = mm, jn
                    break
            if model is None:
                continue
            cfg = parse_yaml_keys(
                d / "wandb_hydra_config_resolved.yaml",
                ["pct_train", "split_id", "dataset"],
            )
            ds_raw = cfg.get("dataset")
            if ds_raw is None:
                # for catboost short-name, derive from stem
                tail = "_".join(stem.split("_")[2:]) if model == "CatBoost" else None
                ds_raw = tail
            ds = norm(ds_raw) if ds_raw else None
            if ds not in PSEUDOBULK_DATASETS:
                continue
            try:
                pct = float(cfg["pct_train"]) if cfg["pct_train"] else fixed_pct
            except (TypeError, ValueError):
                pct = fixed_pct
            if pct is None:
                continue
            split = cfg["split_id"]
            m = load_metrics(d, jname)
            if m is None:
                continue
            rs.append(
                {
                    "model": model,
                    "dataset": ds,
                    "fold": split,
                    "pct_train": pct,
                    "source_dir": str(base.relative_to(RESULTS_BASE)),
                    "run_dir": d.name,
                    **{k: m.get(k) for k in PAPER_METRICS},
                }
            )
        return rs

    rows = collect(sweep) + collect(final, fixed_pct=1.0)
    write_csv(
        OUT_DIR / "pct_train_sweep_raw.csv",
        rows,
        [
            "model",
            "dataset",
            "fold",
            "pct_train",
            "source_dir",
            "run_dir",
            *PAPER_METRICS,
        ],
    )


# ── CD4 GW (pooled variant) ──────────────────────────────────────────────────


def dump_cd4_gw() -> None:
    base = RESULTS_BASE / "cd4_gw_final_filter_pooled"
    sources = [
        (
            "Mean Baseline",
            "mean_baseline_cd4_gw_d",
            "meanbaselinemodel_test_metrics.json",
        ),
        (
            "CatBoost",
            "catboost_topmod_cd4_gw_d",
            "catboost_multiview_test_metrics.json",
        ),
        ("PRESAGE", "presage_cd4_gw_d", "presage_test_metrics.json"),
        ("scGPT", "scgpt_cd4_gw_d", "scgpt_test_metrics.json"),
        ("scLAMBDA", "sclambda_cd4_gw_d", "sclambda_test_metrics.json"),
        ("TabICL", "tabicl_multiview_cd4_gw_d", "tabicl_multiview_test_metrics.json"),
        ("TabPFN", "tabpfn_multiview_cd4_gw_d", "tabicl_multiview_test_metrics.json"),
    ]
    rows = []
    for model, prefix, jname in sources:
        for d in sorted(base.iterdir()):
            if not d.is_dir() or d.name.startswith("2026"):
                continue
            if not d.name.startswith(prefix):
                continue
            stem = d.name.split(",")[0]
            mtch = re.search(r"cd4_gw_d(\d)", stem)
            if mtch is None:
                continue
            donor = f"D{mtch.group(1)}"
            cfg = parse_yaml_keys(d / "wandb_hydra_config_resolved.yaml", ["split_id"])
            m = load_metrics(d, jname)
            if m is None:
                continue
            rows.append(
                {
                    "model": model,
                    "donor": donor,
                    "fold": cfg["split_id"],
                    "run_dir": d.name,
                    **{k: m.get(k) for k in PAPER_METRICS},
                }
            )
    write_csv(
        OUT_DIR / "cd4_gw_raw.csv",
        rows,
        ["model", "donor", "fold", "run_dir", *PAPER_METRICS],
    )


# ── CD4 GW DE-stats (older D1 variant) ───────────────────────────────────────


def dump_cd4_gw_destats() -> None:
    base = RESULTS_BASE / "cd4gw_d1_destats"
    if not base.exists():
        return
    rows = []
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        stem = d.name.split(",")[0]
        cfg = parse_yaml_keys(d / "wandb_hydra_config_resolved.yaml", ["split_id"])
        # find any test metrics json
        logs_dir = d / "logs"
        m = None
        json_name = None
        if logs_dir.is_dir():
            for p in logs_dir.glob("*_test_metrics.json"):
                json_name = p.name
                m = load_metrics(d, json_name)
                if m:
                    break
        if m is None:
            continue
        rows.append(
            {
                "config_stem": stem,
                "fold": cfg["split_id"],
                "metrics_json": json_name,
                "run_dir": d.name,
                **{k: m.get(k) for k in PAPER_METRICS},
            }
        )
    write_csv(
        OUT_DIR / "cd4_gw_destats_raw.csv",
        rows,
        ["config_stem", "fold", "metrics_json", "run_dir", *PAPER_METRICS],
    )


# ── zscape (per-timepoint holdout) ───────────────────────────────────────────


def dump_zscape() -> None:
    """Three CSVs:
      zscape_raw.csv                — fold-level summary (one row per (model, fold, metric))
      zscape_per_condition_raw.csv  — per-(perturbation, timepoint) values per fold
      zscape_per_fold_pearson_raw.csv — per-(model, fold) mean Pearson computed
                                         from predictions.csv (the metric used by Fig 3).

    Pearson is not stored in metrics_summary.csv, so we compute it here from the
    raw predictions and dump alongside the summaries. Mean / std are taken
    across the (perturbation, phenotype) conditions in each fold, with at least
    2 cell types and non-zero variance in both true and predicted vectors.
    """
    base = Path("/hpc/projects/icd.fast.ops/multpert/zscape/results_timepoint_strict")
    if not base.exists():
        return
    timepoints = [18, 24, 36, 48, 72]
    model_dirs = {
        "Mean Baseline": "mean",
        "Bootstrap": "bootstrap",
        "CatBoost": "catboost_mv",
        "TabICL": "tabicl_mv",
        "TabPFN": "tabpfn_mv",
        "Prophet": "prophet",
        "CatBoost (no mv)": "catboost",
        "TabICL (no mv)": "tabicl",
        "TabPFN (no mv)": "tabpfn",
    }
    summary_rows: list[dict] = []
    cond_rows: list[dict] = []
    for label, sub in model_dirs.items():
        d = base / sub
        if not d.is_dir():
            continue
        for fold_dir in sorted(d.iterdir()):
            if not fold_dir.is_dir() or not fold_dir.name.startswith("fold_"):
                continue
            try:
                fold = int(fold_dir.name.split("_")[1])
            except ValueError:
                continue
            tp = timepoints[fold] if fold < len(timepoints) else None
            summary_csv = fold_dir / "metrics_summary.csv"
            if summary_csv.exists():
                try:
                    with open(summary_csv) as f:
                        reader = csv.DictReader(f)
                        for r in reader:
                            summary_rows.append(
                                {
                                    "model": label,
                                    "fold": fold,
                                    "timepoint_held_out": tp,
                                    "metric": r.get("metric"),
                                    "mean": r.get("mean"),
                                    "std": r.get("std"),
                                    "median": r.get("median"),
                                    "n_conditions": r.get("n_conditions"),
                                }
                            )
                except OSError:
                    pass
            cond_csv = fold_dir / "metrics_per_condition.csv"
            if cond_csv.exists():
                try:
                    with open(cond_csv) as f:
                        reader = csv.DictReader(f)
                        for r in reader:
                            cond_rows.append(
                                {
                                    "model": label,
                                    "fold": fold,
                                    "timepoint_held_out": tp,
                                    "perturbation": r.get("iv1"),
                                    "phenotype": r.get("phenotype"),
                                    "spearman": r.get("spearman"),
                                    "spearman_pval": r.get("spearman_pval"),
                                    "r2": r.get("r2"),
                                    "n_cell_types": r.get("n_cell_types"),
                                }
                            )
                except OSError:
                    pass
    write_csv(
        OUT_DIR / "zscape_raw.csv",
        summary_rows,
        [
            "model",
            "fold",
            "timepoint_held_out",
            "metric",
            "mean",
            "std",
            "median",
            "n_conditions",
        ],
    )
    write_csv(
        OUT_DIR / "zscape_per_condition_raw.csv",
        cond_rows,
        [
            "model",
            "fold",
            "timepoint_held_out",
            "perturbation",
            "phenotype",
            "spearman",
            "spearman_pval",
            "r2",
            "n_cell_types",
        ],
    )

    # Compute per-(model, fold) mean Pearson from predictions.csv —
    # not present in metrics_summary.csv but required by Fig 3.
    try:
        import numpy as _np
        from scipy.stats import pearsonr as _pearsonr  # type: ignore
    except ImportError:
        return
    pearson_rows: list[dict] = []
    for label, sub in model_dirs.items():
        d = base / sub
        if not d.is_dir():
            continue
        for fold_dir in sorted(d.iterdir()):
            if not fold_dir.is_dir() or not fold_dir.name.startswith("fold_"):
                continue
            try:
                fold = int(fold_dir.name.split("_")[1])
            except ValueError:
                continue
            tp = timepoints[fold] if fold < len(timepoints) else None
            preds_csv = fold_dir / "predictions.csv"
            if not preds_csv.exists():
                continue
            # tiny streaming parse — avoid pandas dependency at dump time
            groups: dict[tuple[str, str], tuple[list[float], list[float]]] = {}
            with open(preds_csv) as f:
                reader = csv.DictReader(f)
                for r in reader:
                    key = (r.get("iv1") or "", r.get("phenotype") or "")
                    try:
                        v = float(r["value"])
                        p = float(r["pred"])
                    except (TypeError, ValueError, KeyError):
                        continue
                    bucket = groups.setdefault(key, ([], []))
                    bucket[0].append(v)
                    bucket[1].append(p)
            pearsons = []
            for true_v, pred_v in groups.values():
                if len(true_v) < 2:
                    continue
                a = _np.asarray(true_v)
                b = _np.asarray(pred_v)
                if _np.var(a) == 0 or _np.var(b) == 0:
                    continue
                pearsons.append(float(_pearsonr(a, b)[0]))
            if pearsons:
                arr = _np.asarray(pearsons)
                pearson_rows.append(
                    {
                        "model": label,
                        "fold": fold,
                        "timepoint_held_out": tp,
                        "pearson_mean": float(arr.mean()),
                        "pearson_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                        "n_conditions": len(arr),
                    }
                )
    write_csv(
        OUT_DIR / "zscape_per_fold_pearson_raw.csv",
        pearson_rows,
        [
            "model",
            "fold",
            "timepoint_held_out",
            "pearson_mean",
            "pearson_std",
            "n_conditions",
        ],
    )


# ── support-set ablation (random vs fps) ─────────────────────────────────────


def dump_supportset() -> None:
    sources = [
        ("random", RESULTS_BASE / "tfm_supportset_random"),
        ("fps_effect", RESULTS_BASE / "tfm_supportset_fps"),
        ("baseline", RESULTS_BASE / "presage_final_perturbseq"),  # pct=1.0
    ]
    model_jname = {
        "tabicl": "tabicl_multiview_test_metrics.json",
        "tabpfn": "tabicl_multiview_test_metrics.json",  # inherited
    }
    rows = []
    for arm, base in sources:
        if not base.exists():
            continue
        for d in sorted(base.iterdir()):
            if not d.is_dir() or d.name.startswith("2026"):
                continue
            stem = d.name.split(",")[0]
            backend = None
            for k in model_jname:
                if stem.startswith(f"{k}_multiview"):
                    backend = k.upper()
                    break
            if backend is None:
                continue
            mtch = re.match(r"(?:tabicl|tabpfn)_multiview_(.+?)(?:_perturbseq)?$", stem)
            ds = mtch.group(1) if mtch else None
            cfg = parse_yaml_keys(
                d / "wandb_hydra_config_resolved.yaml",
                ["pct_train", "split_id", "train_selection"],
            )
            m = load_metrics(d, model_jname[backend.lower()])
            if m is None:
                continue
            try:
                pct = float(cfg["pct_train"]) if cfg["pct_train"] else 1.0
            except (TypeError, ValueError):
                pct = 1.0
            sel = cfg.get("train_selection") or arm
            rows.append(
                {
                    "backend": backend,
                    "dataset": ds,
                    "fold": cfg["split_id"],
                    "pct_train": pct,
                    "train_selection": sel,
                    "arm": arm,
                    "run_dir": d.name,
                    **{k: m.get(k) for k in PAPER_METRICS},
                }
            )
    write_csv(
        OUT_DIR / "supportset_ablation_raw.csv",
        rows,
        [
            "backend",
            "dataset",
            "fold",
            "pct_train",
            "train_selection",
            "arm",
            "run_dir",
            *PAPER_METRICS,
        ],
    )


# ── geometry / output decomposition ablation ─────────────────────────────────


def dump_geometry_ablation() -> None:
    base = RESULTS_BASE / "tfm_decomp_ablation"
    if not base.exists():
        return
    rows = []
    for d in sorted(base.iterdir()):
        if not d.is_dir() or d.name.startswith("2026"):
            continue
        stem = d.name.split(",")[0]
        backend = (
            "TabICL"
            if stem.startswith("tabicl_multiview")
            else ("TabPFN" if stem.startswith("tabpfn_multiview") else None)
        )
        if backend is None:
            continue
        mtch = re.match(r"(?:tabicl|tabpfn)_multiview_(.+?)_perturbseq$", stem)
        ds = mtch.group(1) if mtch else None
        cfg = parse_yaml_keys(
            d / "wandb_hydra_config_resolved.yaml",
            ["split_id", "y_decomposition", "geometry_seed"],
        )
        jname = "tabicl_multiview_test_metrics.json"
        m = load_metrics(d, jname)
        if m is None:
            continue
        rows.append(
            {
                "backend": backend,
                "dataset": ds,
                "fold": cfg["split_id"],
                "y_decomposition": cfg["y_decomposition"],
                "geometry_seed": cfg["geometry_seed"],
                "run_dir": d.name,
                **{k: m.get(k) for k in PAPER_METRICS},
            }
        )
    write_csv(
        OUT_DIR / "geometry_ablation_raw.csv",
        rows,
        [
            "backend",
            "dataset",
            "fold",
            "y_decomposition",
            "geometry_seed",
            "run_dir",
            *PAPER_METRICS,
        ],
    )


# ── linear-probe results (P1-P4 across reps) ─────────────────────────────────


def dump_probe_tfm() -> None:
    base = RESULTS_BASE / "tfm_probe_ablation"
    if not base.exists():
        return
    rows = []
    for d in sorted(base.iterdir()):
        if not d.is_dir() or "fold" not in d.name:
            continue
        json_path = d / "probe_results.json"
        if not json_path.exists():
            continue
        try:
            with open(json_path) as f:
                payload = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        flat = payload.get("flat_metrics", {})
        backend = payload.get("backend")
        ds = payload.get("dataset")
        fold = payload.get("fold_id")
        for key, val in flat.items():
            mtch = re.match(r"probe/([^/]+)/([^/]+)/([^/]+)/(.+)$", key)
            if mtch is None:
                continue
            rep, split, task, metric = mtch.groups()
            rows.append(
                {
                    "backend": backend,
                    "dataset": ds,
                    "fold": fold,
                    "rep": rep,
                    "split": split,
                    "task": task,
                    "metric": metric,
                    "value": val,
                }
            )
    write_csv(
        OUT_DIR / "probe_tfm_representations_raw.csv",
        rows,
        ["backend", "dataset", "fold", "rep", "split", "task", "metric", "value"],
    )


# ── cell-eval (OpenProblems benchmark) ───────────────────────────────────────
# The cell-eval pipeline writes two summary CSVs per campaign:
#   all_per_drug_results.csv — one row per (drug, model, donor, cell_type)
#   all_agg_results.csv      — per-(model, donor, cell_type) aggregate stats
# We dump both since they are the canonical raw artefacts for the table.

CELL_EVAL_COLS = [
    "perturbation",
    "model",
    "donor",
    "cell_type",
    "pearson_delta",
    "de_spearman_sig",
    "de_direction_match",
    "de_sig_genes_recall",
    "discrimination_score_cosine",
    "pearson_edistance",
    "discrimination_score_l1",
    "discrimination_score_l2",
    "clustering_agreement",
    "overlap_at_50",
    "overlap_at_100",
    "overlap_at_200",
    "overlap_at_500",
    "precision_at_50",
    "precision_at_100",
    "precision_at_200",
    "precision_at_500",
    "pr_auc",
    "roc_auc",
    "mse",
    "mae",
    "mse_delta",
    "mae_delta",
    "de_spearman_lfc_sig",
    "de_nsig_counts_real",
    "de_nsig_counts_pred",
]


def _copy_cell_eval(src_csv: Path, out_name: str, cols: list[str]) -> None:
    if not src_csv.exists():
        return
    rows = []
    with open(src_csv) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({c: r.get(c) for c in cols})
    write_csv(OUT_DIR / out_name, rows, cols)


def dump_cell_eval_2k() -> None:
    """OpenProblems 2k HVG benchmark — raw per-drug values + per-(model,donor,ct)
    aggregate stats. Same source the .tex tables (``cell_eval_openproblems``,
    ``ot_vs_nn``) read from.
    """
    base = RESULTS_BASE / "openproblems_hvg2k" / "cell_eval"
    _copy_cell_eval(
        base / "all_per_drug_results.csv",
        "cell_eval_openproblems_perdrug_raw.csv",
        CELL_EVAL_COLS,
    )
    # all_agg_results.csv has a "statistic" column with rows for count, mean,
    # std, etc. — keep all rows so users can reconstruct mean / SEM cleanly.
    src = base / "all_agg_results.csv"
    if src.exists():
        rows = []
        with open(src) as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(dict(r))
        if rows:
            fieldnames = list(rows[0].keys())
            write_csv(OUT_DIR / "cell_eval_openproblems_agg_raw.csv", rows, fieldnames)


def dump_cell_eval_5k() -> None:
    """HVG (5k) cell-eval — same schema as 2k.
    Note: the dir is named ``openproblems_hvg`` (no ``5k`` suffix).
    """
    base = RESULTS_BASE / "openproblems_hvg" / "cell_eval"
    _copy_cell_eval(
        base / "all_per_drug_results.csv",
        "cell_eval_hvg5k_perdrug_raw.csv",
        CELL_EVAL_COLS,
    )
    src = base / "all_agg_results.csv"
    if src.exists():
        rows = []
        with open(src) as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(dict(r))
        if rows:
            fieldnames = list(rows[0].keys())
            write_csv(OUT_DIR / "cell_eval_hvg5k_agg_raw.csv", rows, fieldnames)


def dump_context_sweep() -> None:
    """Cell-eval context-cell-count sweep (10%/25%/50%/75%/100% subsamples).
    Source: ``openproblems_hvg/cell_eval_subsample/all_per_drug_results.csv``.
    """
    base = RESULTS_BASE / "openproblems_hvg" / "cell_eval_subsample"
    _copy_cell_eval(
        base / "all_per_drug_results.csv",
        "context_sweep_perdrug_raw.csv",
        CELL_EVAL_COLS,
    )
    src = base / "all_agg_results.csv"
    if src.exists():
        rows = []
        with open(src) as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(dict(r))
        if rows:
            fieldnames = list(rows[0].keys())
            write_csv(OUT_DIR / "context_sweep_agg_raw.csv", rows, fieldnames)


# ── CD4 GW DE-stats (legacy) ────────────────────────────────────────────────
# The cd4gw_d1_destats result dir was deleted from disk. The values shown in
# tables/cd4_gw_destats_results.tex were aggregated when those runs existed.
# We write a tombstone CSV documenting the loss so the repo stays self-
# describing.


def dump_cd4_gw_destats_tombstone() -> None:
    base = RESULTS_BASE / "cd4gw_d1_destats"
    if base.exists():
        return  # the dir came back; let the regular dumper handle it
    note_path = OUT_DIR / "cd4_gw_destats_raw.MISSING.txt"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(
        "The result directory\n"
        f"  {base}\n"
        "was removed before this dump was run. The aggregated values\n"
        "shown in paper/tables/cd4_gw_destats_results.tex are the only\n"
        "remaining record. To regenerate raw values, re-launch the\n"
        "experiments via experiments/scripts/submit_cd4gw_destats_*.sh.\n"
    )
    print(f"  wrote {note_path.name} (tombstone)")


# ── sweep TSV figures (decomposition / PCA sweep / modality LOO) ────────────
# Source TSVs are internal experiment logs (not distributed); these dumps skip
# gracefully when absent. The figure-ready CSVs are checked in under tables/raw/.

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _filter_tsv_to_csv(
    tsv_path: Path, mask: callable, out_name: str, extra_cols: dict | None = None
) -> None:
    """Filter rows of a TSV by a row-predicate, write a tidy CSV."""
    if not tsv_path.exists():
        print(f"  [skip] {out_name}: source TSV not found: {tsv_path}")
        return
    with open(tsv_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        all_rows = list(reader)
    if not all_rows:
        return
    matched = [r for r in all_rows if mask(r)]
    if not matched:
        print(f"  [skip] {out_name}: 0 matching rows in {tsv_path.name}")
        return
    if extra_cols:
        for r in matched:
            for k, fn in extra_cols.items():
                r[k] = fn(r)
    fieldnames = list(matched[0].keys())
    write_csv(OUT_DIR / out_name, matched, fieldnames)


def dump_pca_sweep() -> None:
    """Fig `fig:pca_sweep` — output / input PCA dimension sweep.
    Source: internal experiment log (not distributed).
    Rows kept: exp_type in {best3b_ypca, best3b_xpca}.
    """
    tsv = REPO_ROOT / "internal_logs" / "jurkat_v5_results.tsv"
    keep = {"best3b_ypca", "best3b_xpca"}

    def mask(r: dict) -> bool:
        return (r.get("exp_type") or "") in keep

    # add a parsed dim column for convenience
    def parse_dim(r: dict) -> str:
        kp = r.get("key_params") or ""
        for prefix in ("y_pca", "x_pca"):
            m = re.search(rf"{prefix}=(\d+)", kp)
            if m:
                return m.group(1)
        return ""

    _filter_tsv_to_csv(
        tsv, mask, "pca_sweep_raw.csv", extra_cols={"parsed_pca_dim": parse_dim}
    )


def dump_modality_loo() -> None:
    """Fig `fig:modality_loo` — modality leave-one-out ablation.
    Source: ``modality_loo_perturbseq/`` (this campaign).
    Scope: 2 models (TabICL, TabPFN) x 2 datasets (Jurkat, RPE1 Essential)
    x 7 conditions (1 baseline + 6 LOO drops) x 5 folds = 140 runs.

    The condition for each run is recovered by inspecting which of the 6 top
    modalities is MISSING from `modality_pickle_paths`:
      - all 6 present → "baseline"
      - one missing → "loo_no_<short>"
    """
    base = RESULTS_BASE / "modality_loo_perturbseq"
    if not base.exists():
        return
    top_keys = {
        "esm_gene2esm": "esm",
        "biogpt_gene2biogpt": "biogpt",
        "funk_cellprofiler": "funk",
        "stringdb_human_medium": "strmed",
        "stringdb_human_highest": "strhigh",
        "crispr_gene_effect_depmap": "crispr",
    }
    rows = []
    for run_dir in sorted(base.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith("2026"):
            continue
        stem = run_dir.name.split(",")[0]
        if stem.startswith("tabicl_multiview"):
            backend = "TabICL"
        elif stem.startswith("tabpfn_multiview"):
            backend = "TabPFN"
        else:
            continue
        if "nadig_jurkat" in stem:
            dataset = "nadig_jurkat"
        elif "rpe1_essential" in stem:
            dataset = "replogle_rpe1_essential_unfiltered"
        else:
            continue
        cfg_p = run_dir / "wandb_hydra_config_resolved.yaml"
        if not cfg_p.exists():
            continue
        # Determine condition by checking which top keys are present
        present = set()
        with open(cfg_p) as f:
            in_paths = False
            for line in f:
                if line.startswith("  modality_pickle_paths:"):
                    in_paths = True
                    continue
                if in_paths:
                    if line and not line.startswith("    "):
                        in_paths = False
                        continue
                    for k in top_keys:
                        if line.lstrip().startswith(f"{k}:"):
                            present.add(k)
        missing = set(top_keys) - present
        if not missing:
            condition = "baseline"
        elif len(missing) == 1:
            condition = f"loo_no_{top_keys[next(iter(missing))]}"
        else:
            continue  # unexpected (shouldn't happen with the new yamls)
        # split_id
        split = parse_yaml_keys(cfg_p, ["split_id"])["split_id"]
        m = load_metrics(run_dir, "tabicl_multiview_test_metrics.json")
        if m is None:
            continue
        rows.append(
            {
                "backend": backend,
                "dataset": dataset,
                "fold": split,
                "condition": condition,
                "run_dir": run_dir.name,
                **{k: m.get(k) for k in PAPER_METRICS},
            }
        )
    write_csv(
        OUT_DIR / "modality_loo_raw.csv",
        rows,
        ["backend", "dataset", "fold", "condition", "run_dir", *PAPER_METRICS],
    )


# ── main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    print(f"Writing raw CSVs to {OUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in [
        dump_pseudobulk_perturbseq,
        dump_pseudobulk_multimodal,
        dump_pct_train_sweep,
        dump_cd4_gw,
        dump_cd4_gw_destats,
        dump_cd4_gw_destats_tombstone,
        dump_zscape,
        dump_supportset,
        dump_geometry_ablation,
        dump_probe_tfm,
        dump_cell_eval_2k,
        dump_cell_eval_5k,
        dump_context_sweep,
        dump_pca_sweep,
        dump_modality_loo,
    ]:
        print(f"\n→ {fn.__name__}")
        try:
            fn()
        except Exception as e:
            print(f"  [error] {fn.__name__}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
