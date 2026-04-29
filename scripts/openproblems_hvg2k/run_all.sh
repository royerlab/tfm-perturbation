#!/usr/bin/env bash
# Submit all OpenProblems HVG2k benchmarks (7 model×matching combos).
# Expected: 21 SLURM jobs (7 scripts × 3 donors).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== OpenProblems HVG2k Benchmark Suite ==="
echo ""

echo "--- TabICL OT ---"
bash "$SCRIPT_DIR/run_tabicl_ot.sh"
echo ""

echo "--- TabICL NN ---"
bash "$SCRIPT_DIR/run_tabicl_nn.sh"
echo ""

echo "--- CatBoost OT ---"
bash "$SCRIPT_DIR/run_catboost_ot.sh"
echo ""

echo "--- CatBoost NN ---"
bash "$SCRIPT_DIR/run_catboost_nn.sh"
echo ""

echo "--- TabPFN OT ---"
bash "$SCRIPT_DIR/run_tabpfn_ot.sh"
echo ""

echo "--- TabPFN NN ---"
bash "$SCRIPT_DIR/run_tabpfn_nn.sh"
echo ""

echo "--- STACK ---"
bash "$SCRIPT_DIR/run_stack.sh"
echo ""

echo "=== All 21 HVG2k jobs submitted. Monitor with: squeue -u \$USER ==="
