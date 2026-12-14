#!/usr/bin/env bash
# Run the complete analysis in order. Requires the conda environment (environment.yml)
# and the six PPMI input files (see README.md).
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")/scripts"
for script in 01_inventory.py 02_assign_cv_folds.py 03_eda.py 04_prepare_cohorts.py \
              05_train_evaluate.py 06_sensitivity_and_figures.py; do
  echo "=== ${script}"
  python "${script}"
done
