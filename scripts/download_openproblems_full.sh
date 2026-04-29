#!/usr/bin/env bash
# Download the full OpenProblems NeurIPS 2023 single-cell counts from public S3.
# No AWS credentials needed (--no-sign-request).
set -euo pipefail

DEST=/hpc/projects/icd.fast.ops/multpert/gexp_pred_results/stack_data/openproblems-full
mkdir -p "$DEST"

echo "Downloading sc_counts_reannotated_with_counts.h5ad → $DEST/sc_counts.h5ad"
aws s3 cp --no-sign-request \
  s3://openproblems-bio/public/neurips-2023-competition/sc_counts_reannotated_with_counts.h5ad \
  "$DEST/sc_counts.h5ad"

echo "Done. File size:"
ls -lh "$DEST/sc_counts.h5ad"
