"""Parse autoresearch v2 experiment results from output directories.

Scans all tabicl_v2_* project directories for completed experiments.
Extracts metrics from JSON files or falls back to parsing log files.
"""

import json
import re
import sys
from pathlib import Path

import yaml

BASE_DIR = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results")
RESULTS_TSV = Path("/hpc/mydata/giovanni.palla/repos/ops_multi_modal/autoresearch/multi_dataset_v2/multi_dataset_v2_results.tsv")

CONFIG_TO_DATASET = {
    "tabicl_multiview_nadig_hepg2": "nadig_hepg2",
    "tabicl_multiview_nadig_jurkat": "nadig_jurkat",
    "tabicl_multiview_replogle_k562_essential_unfiltered": "replogle_k562",
    "tabicl_multiview_replogle_rpe1_essential_unfiltered": "replogle_rpe1",
}

METRICS_PREFIX = "tabicl_multiview"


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

    val = None
    test = None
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
    # Check for .hydra/overrides.yaml in the output dir
    overrides_file = output_dir / ".hydra" / "overrides.yaml"
    if overrides_file.exists():
        try:
            overrides = yaml.safe_load(overrides_file.read_text())
            if isinstance(overrides, list):
                # Filter out infrastructure overrides
                task_overrides = [
                    o for o in overrides
                    if not any(o.startswith(p) for p in ("hydra.", "launcher", "logger.", "~"))
                ]
                return " ".join(task_overrides)
        except Exception:
            pass
    return ""


def find_submitit_logs(sweep_dir: Path) -> list[Path]:
    """Find all submitit log files in a sweep directory."""
    submitit_dir = sweep_dir / ".submitit"
    if not submitit_dir.exists():
        return []
    logs = []
    for job_dir in submitit_dir.iterdir():
        if job_dir.is_dir():
            for f in job_dir.glob("*_0_log.out"):
                logs.append(f)
    return logs


def scan_project(project_name: str) -> list[dict]:
    """Scan all output dirs under a project for results."""
    project_dir = BASE_DIR / project_name
    if not project_dir.exists():
        print(f"  [skip] {project_dir} not found", file=sys.stderr)
        return []

    results = []
    for output_dir in sorted(project_dir.iterdir()):
        if output_dir.name.startswith("."):
            continue

        # Skip timestamp dirs (Hydra sweep dirs) - scan them separately for logs
        if re.match(r"\d{4}-\d{2}-\d{2}", output_dir.name):
            continue

        folder_name = output_dir.name
        config_name = folder_name.split(",")[0] if "," in folder_name else folder_name
        dataset = CONFIG_TO_DATASET.get(config_name, config_name)

        # Try JSON metrics first
        val_metrics, test_metrics = find_metrics_json(output_dir)

        # If no JSON, try parsing from submitit logs
        if val_metrics is None:
            # Find the corresponding sweep dir and log
            for sweep_dir in sorted(project_dir.iterdir()):
                if re.match(r"\d{4}-\d{2}-\d{2}", sweep_dir.name):
                    for sub_dir in sorted((sweep_dir).iterdir()):
                        if sub_dir.is_dir() and re.match(r"\d{2}-\d{2}-\d{2}", sub_dir.name):
                            for log_file in find_submitit_logs(sub_dir):
                                log_val, log_test = parse_metrics_from_log(log_file)
                                if log_val is not None:
                                    # Check if this log corresponds to this output_dir
                                    log_text = log_file.read_text()
                                    if folder_name in log_text or output_dir.name in log_text:
                                        val_metrics = log_val
                                        test_metrics = log_test

        val_mse, val_cos = extract_key_metrics(val_metrics)
        test_mse, test_cos = extract_key_metrics(test_metrics)

        # Get overrides
        overrides = get_overrides_from_hydra(output_dir)

        results.append({
            "dataset": dataset,
            "folder": folder_name,
            "val_mse": val_mse,
            "val_cos": val_cos,
            "test_mse": test_mse,
            "test_cos": test_cos,
            "has_results": val_metrics is not None,
            "overrides": overrides,
        })

    return results


def main():
    projects = [
        "tabicl_v2_test",
        "tabicl_v2_baselines",
        "tabicl_v2_nmfica",
        "tabicl_v2_fusion",
        "tabicl_v2_ypca",
    ]

    all_results = []
    for project in projects:
        results = scan_project(project)
        for r in results:
            r["project"] = project
        all_results.extend(results)

    # Print summary
    print(f"\n{'='*110}")
    print(f"Autoresearch v2 Results Summary ({len(all_results)} experiments found)")
    print(f"{'='*110}")

    completed = [r for r in all_results if r["has_results"]]
    pending = [r for r in all_results if not r["has_results"]]

    if completed:
        print(f"\nCompleted ({len(completed)}):")
        print(f"{'Dataset':<20} {'Project':<25} {'Val MSE':<12} {'Val Cos':<12} {'Test MSE':<12} {'Test Cos':<12}")
        print("-" * 95)
        for r in sorted(completed, key=lambda x: (x["dataset"], x["val_mse"])):
            print(f"{r['dataset']:<20} {r['project']:<25} {r['val_mse']:<12.6f} {r['val_cos']:<12.6f} {r['test_mse']:<12.6f} {r['test_cos']:<12.6f}")

    if pending:
        print(f"\nPending/Running ({len(pending)}):")
        for r in pending:
            print(f"  {r['dataset']:<20} {r['project']:<25} {r['folder'][:60]}")

    # Per-dataset best
    if completed:
        print(f"\n{'='*80}")
        print("Per-Dataset Best (by val MSE, lower is better):")
        print(f"{'='*80}")
        datasets = sorted(set(r["dataset"] for r in completed))
        for ds in datasets:
            ds_results = [r for r in completed if r["dataset"] == ds]
            best = min(ds_results, key=lambda x: x["val_mse"])
            print(f"  {ds:<25} Val MSE={best['val_mse']:.6f} Cos={best['val_cos']:.6f} [{best['project']}] {best['folder'][:50]}")

    # Write to TSV
    if completed:
        print(f"\nWriting {len(completed)} results to {RESULTS_TSV}")
        with open(RESULTS_TSV, "w") as f:
            f.write("dataset\texp_id\texp_type\tval_mse_top20\tval_cos_top20\ttest_mse_top20\ttest_cos_top20\tstatus\tdescription\thydra_overrides\n")
            for i, r in enumerate(sorted(completed, key=lambda x: (x["dataset"], x["val_mse"]))):
                exp_type = r["project"].replace("tabicl_v2_", "")
                status = "keep" if r["val_mse"] > 0 else "crash"
                f.write(f"{r['dataset']}\t{i}\t{exp_type}\t{r['val_mse']:.6f}\t{r['val_cos']:.6f}\t{r['test_mse']:.6f}\t{r['test_cos']:.6f}\t{status}\t{r['folder'][:80]}\t{r.get('overrides', '')}\n")


if __name__ == "__main__":
    main()
