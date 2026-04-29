#!/bin/bash
# Check y-PCA ablation experiment status and results
set -euo pipefail

echo "=== y-PCA Ablation Job Status ==="
squeue -u giovanni.palla --format="%.18i %.20j %.8T %.10M %.20R" 2>/dev/null | grep -E "28897528|28897620|28897839|28897840|28897841|JOBID" || echo "(no jobs in queue — all finished)"

echo ""
echo "=== Job Completion Status ==="
sacct -j 28897528,28897620,28897839,28897840,28897841 \
  --format=JobID%20,JobName,State,ExitCode,Elapsed,Start \
  --noheader 2>/dev/null | grep -v "\.batch\|\.extern" || echo "(no accounting data yet)"

echo ""
echo "=== Results Directory ==="
for dir in /hpc/projects/icd.fast.ops/multpert/gexp_pred_results/tabicl-ypca-ablation/2026-03-23/*/; do
  echo "--- $dir ---"
  for sub in "$dir"*/; do
    if [ -d "$sub" ]; then
      metrics_file="$sub/tabicl_multiview/tabicl_multiview_val_metrics.json"
      if [ -f "$metrics_file" ]; then
        echo "  $(basename "$sub"): $(python3 -c "
import json, sys
with open('$metrics_file') as f: d = json.load(f)
s = d.get('summary', {})
print(f'val_rel_mse_top20de={s.get(\"paper_relative_mse_top20de\",\"N/A\")}')
" 2>/dev/null || echo "  parse error")"
      else
        echo "  $(basename "$sub"): (no results yet)"
      fi
    fi
  done
done
