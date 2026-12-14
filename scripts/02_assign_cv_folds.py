"""
02_assign_cv_folds.py  — evaluation-data protection

Run BEFORE any outcome-informed exploration.

Design: repeated NESTED cross-validation
instead of a single held-out test set, because the matched biomarker cohort is
small (a few hundred participants) and a 20 % holdout would give very noisy
performance estimates.

Here we fix the OUTER folds once, at the participant level, for every PATNO in
the curated file, using only the participant ID and a fixed seed (no outcome,
no predictors). Later scripts restrict these assignments to the eligible
cohort, so every model and feature set is evaluated on identical splits.
Because each participant has exactly one row in the modelling table, all
visits of a participant are automatically in the same fold. Family/relatedness
information is not available in these files, so related participants cannot
be kept together (documented limitation).

Output: data/interim/cv_outer_folds.parquet  (PATNO, repeat_1..repeat_5 fold ids 0-4)
"""
import os

import numpy as np
import pandas as pd

from project_config import load_config

config = load_config()

N_REPEATS = 5
N_FOLDS = 5
seed = config["reproducibility"]["random_seed"]

curated = pd.read_parquet(os.path.join(config["paths"]["interim_dir"], "raw_curated.parquet"))
patnos = np.sort(curated["PATNO"].unique())

rng = np.random.default_rng(seed)
folds = pd.DataFrame({"PATNO": patnos})
for repeat in range(1, N_REPEATS + 1):
    # Balanced assignment: repeat 0..4 to cover everyone, then shuffle.
    fold_ids = np.resize(np.arange(N_FOLDS), len(patnos))
    folds[f"repeat_{repeat}"] = rng.permutation(fold_ids)

assert folds["PATNO"].is_unique
out = os.path.join(config["paths"]["interim_dir"], "cv_outer_folds.parquet")
folds.to_parquet(out, index=False)
print(f"Saved outer-fold assignments for {len(folds)} participants "
      f"({N_REPEATS} repeats x {N_FOLDS} folds): {out}")
print(folds.drop(columns="PATNO").apply(lambda c: c.value_counts().sort_index()).to_string())
