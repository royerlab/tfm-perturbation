"""Parse K562 essential unfiltered autoresearch results.

Scans tabicl_k562_autoresearch_* project directories for completed experiments.
Extracts metrics from JSON files or falls back to parsing log files.
"""

import json
import re
import sys
from pathlib import Path

import yaml

BASE_DIR = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results")
RESULTS_TSV = Path(__file__).parent / "k562_autoresearch_results.tsv"

PROJECTS = [
    "tabicl_k562_autoresearch_b1",
    "tabicl_k562_autoresearch_b2",
    # LOO experiments (each modality gets its own project dir)
    "tabicl_k562_autoresearch_loo_no_ops_dinov3_phase",
    "tabicl_k562_autoresearch_loo_no_funk_cellprofiler",
    "tabicl_k562_autoresearch_loo_no_biogpt_gene2biogpt",
    "tabicl_k562_autoresearch_loo_no_esm_gene2esm",
    "tabicl_k562_autoresearch_loo_no_stringdb_human_medium",
    "tabicl_k562_autoresearch_loo_no_stringdb_human_highest",
    "tabicl_k562_autoresearch_loo_no_crispr_gene_effect_depmap",
]

METRICS_PREFIX = "tabicl_multiview"

# Known modality names for LOO detection
MODALITIES = [
    "ops_dinov3_phase",
    "funk_cellprofiler",
    "biogpt_gene2biogpt",
    "esm_gene2esm",
    "stringdb_human_medium",
    "stringdb_human_highest",
    "crispr_gene_effect_depmap",
]


def find_metrics_json(output_dir: Path) -> tuple[dict | None, dict | None]:
    """Find val and test metrics JSON in output dir."""
    logs_dir = output_dir / "logs"
    if not logs_dir.exists():
        return None, None
    val_file = logs_dir / f"{METRICS_PREFIX}_val_metrics.json"
    test_file = logs_dir / f"{METRICS_PREFIX}_test_metrics.json"
    val = json.load(open(val_file)) if val_file.exists() else None
    test = json.load(open(test_file)) if test_file.exists() else None
    return val, test


def parse_metrics_from_log(log_path: Path) -> tuple[dict | None, dict | None]:
    """Extract fused val/test metrics from submitit log file."""
    if not log_path.exists():
        return None, None
    text = log_path.read_text()
    val_match = re.search(r"Fused validation summary metrics: ({.*?})", text)
    test_match = re.search(r"Fused test summary metrics: ({.*?})", text)
    val, test = None, None
    if val_match:
        try:
            val = {"summary": eval(val_match.group(1))}
        except Exception:
            pass
    if test_match:
        try:
            test = {"summary": eval(test_match.group(1))}
        except Exception:
            pass
    return val, test


def extract_key_metrics(metrics: dict | None) -> tuple[float, float]:
    """Extract primary MSE and cosine metrics."""
    if metrics is None:
        return 0.0, 0.0
    summary = metrics.get("summary", {})
    mse = summary.get("paper_relative_mse_top20_de", 0.0)
    cos = summary.get("paper_cosine_top20_de", 0.0)
    return mse, cos


def get_overrides_from_hydra(output_dir: Path) -> str:
    """Extract Hydra overrides from the sweep output config."""
    overrides_file = output_dir / ".hydra" / "overrides.yaml"
    if overrides_file.exists():
        try:
            overrides = yaml.safe_load(overrides_file.read_text())
            if isinstance(overrides, list):
                task_overrides = [
                    o for o in overrides
                    if not any(o.startswith(p) for p in ("hydra.", "launcher", "logger.", "~"))
                ]
                return " ".join(task_overrides)
        except Exception:
            pass
    return ""


def get_removed_modality(output_dir: Path) -> str:
    """Detect which modality was removed (for LOO experiments)."""
    overrides_file = output_dir / ".hydra" / "overrides.yaml"
    if overrides_file.exists():
        try:
            overrides = yaml.safe_load(overrides_file.read_text())
            if isinstance(overrides, list):
                for o in overrides:
                    if o.startswith("~model.modality_pickle_paths."):
                        return o.replace("~model.modality_pickle_paths.", "")
        except Exception:
            pass
    return ""


def make_description(overrides: str, removed_mod: str, project: str) -> str:
    """Create human-readable description from overrides."""
    # Detect LOO from project name
    if "_loo_no_" in project:
        mod = project.split("_loo_no_")[-1]
        return f"LOO: remove {mod}"
    if removed_mod:
        return f"LOO: remove {removed_mod}"
    if not overrides or overrides.strip() == "data.split_id=0":
        return "baseline (defaults)"
    # Simplify common overrides
    desc_parts = []
    for o in overrides.split():
        if o.startswith("data.split_id="):
            continue
        key = o.split("=")[0].replace("model.", "").replace("tabicl_regressor.", "")
        val = o.split("=")[1] if "=" in o else ""
        desc_parts.append(f"{key}={val}")
    return " ".join(desc_parts) if desc_parts else "baseline"


def find_output_dirs(project_dir: Path) -> list[Path]:
    """Find all experiment output dirs (handle Hydra sweep structure)."""
    dirs = []
    for item in sorted(project_dir.iterdir()):
        if item.name.startswith("."):
            continue
        # Hydra sweep: date/time/N structure
        if re.match(r"\d{4}-\d{2}-\d{2}", item.name):
            for time_dir in sorted(item.iterdir()):
                if time_dir.is_dir() and re.match(r"\d{2}-\d{2}-\d{2}", time_dir.name):
                    # Check for numbered subdirs (multirun)
                    numbered = [d for d in sorted(time_dir.iterdir()) if d.is_dir() and d.name.isdigit()]
                    if numbered:
                        dirs.extend(numbered)
                    elif (time_dir / "logs").exists() or (time_dir / ".hydra").exists():
                        dirs.append(time_dir)
        elif item.is_dir() and ((item / "logs").exists() or (item / ".hydra").exists()):
            dirs.append(item)
    return dirs


def scan_project(project_name: str) -> list[dict]:
    """Scan all output dirs under a project for results."""
    project_dir = BASE_DIR / project_name
    if not project_dir.exists():
        print(f"  [skip] {project_dir} not found", file=sys.stderr)
        return []

    results = []
    output_dirs = find_output_dirs(project_dir)
    print(f"  [{project_name}] Found {len(output_dirs)} output dirs", file=sys.stderr)

    for output_dir in output_dirs:
        val_metrics, test_metrics = find_metrics_json(output_dir)
        val_mse, val_cos = extract_key_metrics(val_metrics)
        test_mse, test_cos = extract_key_metrics(test_metrics)
        overrides = get_overrides_from_hydra(output_dir)
        removed_mod = get_removed_modality(output_dir)
        description = make_description(overrides, removed_mod, project_name)

        results.append({
            "project": project_name,
            "output_dir": str(output_dir),
            "val_mse": val_mse,
            "val_cos": val_cos,
            "test_mse": test_mse,
            "test_cos": test_cos,
            "has_results": val_metrics is not None,
            "overrides": overrides,
            "removed_mod": removed_mod,
            "description": description,
        })

    return results


def main():
    all_results = []
    for project in PROJECTS:
        results = scan_project(project)
        all_results.extend(results)

    completed = [r for r in all_results if r["has_results"]]
    pending = [r for r in all_results if not r["has_results"]]

    print(f"\n{'='*100}")
    print(f"K562 Autoresearch Results ({len(completed)} completed, {len(pending)} pending)")
    print(f"{'='*100}")

    if completed:
        # Sort by val_mse
        completed_sorted = sorted(completed, key=lambda x: x["val_mse"])
        print(f"\n{'#':<4} {'Val MSE':<12} {'Val Cos':<12} {'Test MSE':<12} {'Test Cos':<12} {'Description'}")
        print("-" * 95)
        for i, r in enumerate(completed_sorted, 1):
            marker = " *" if i == 1 else ""
            print(f"{i:<4} {r['val_mse']:<12.6f} {r['val_cos']:<12.6f} {r['test_mse']:<12.6f} {r['test_cos']:<12.6f} {r['description']}{marker}")

        # Summary
        best = completed_sorted[0]
        baseline = next((r for r in completed if "baseline" in r["description"]), None)
        if baseline and baseline["val_mse"] > 0:
            improvement = (baseline["val_mse"] - best["val_mse"]) / baseline["val_mse"] * 100
            print(f"\nBaseline MSE: {baseline['val_mse']:.6f}")
            print(f"Best MSE:     {best['val_mse']:.6f} ({improvement:+.2f}%) — {best['description']}")
        else:
            print(f"\nBest MSE: {best['val_mse']:.6f} — {best['description']}")

    if pending:
        print(f"\nPending/Running ({len(pending)}):")
        for r in pending:
            print(f"  {r['description']:<50} {r['output_dir'][-60:]}")

    # Write TSV
    if completed:
        print(f"\nWriting {len(completed)} results to {RESULTS_TSV}")
        with open(RESULTS_TSV, "w") as f:
            f.write("exp_id\tval_mse\tval_cos\ttest_mse\ttest_cos\tstatus\tdescription\thydra_overrides\n")
            for i, r in enumerate(sorted(completed, key=lambda x: x["val_mse"])):
                status = "keep" if r["val_mse"] > 0 else "crash"
                f.write(
                    f"{i}\t{r['val_mse']:.6f}\t{r['val_cos']:.6f}\t"
                    f"{r['test_mse']:.6f}\t{r['test_cos']:.6f}\t"
                    f"{status}\t{r['description']}\t{r.get('overrides', '')}\n"
                )


if __name__ == "__main__":
    main()
