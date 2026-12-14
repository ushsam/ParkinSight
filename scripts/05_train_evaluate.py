"""
05_train_evaluate.py  — primary supervised learning

Repeated nested CV (outer 5 folds x 5 repeats from 02_assign_cv_folds.py, inner 5-fold tuning,
inner metric = MSE) for:
  Cohort A: M0 (clinical)                       — dummy, ridge, random forest
  Cohort B: M0 … M4 (identical participants)    — dummy, ridge, random forest
Then: performance tables, paired participant bootstrap for biomarker increments,
Ridge coefficient stability, held-out grouped permutation importance.

Inputs : data/processed/analysis_dataset.parquet (04_prepare_cohorts.py)
Outputs: results/predictions/primary_oof_predictions.parquet (participant-level)
         results/models/primary_fit_info.csv (hyperparameters, train/test R2 per fit)
         results/tables/primary_performance.csv, incremental_biomarker_contribution.csv,
         ridge_coefficients.csv, permutation_importance.csv, ridge_alpha_selection.csv
"""
import os

import pandas as pd

from modeling_utils import (CONFIG, FEATURE_SETS, RIDGE_GRID, paired_bootstrap, run_nested_cv,
                            summarise_performance)

TABLES = CONFIG["paths"]["tables_dir"]
PRED_DIR = CONFIG["paths"]["predictions_dir"]
MODEL_DIR = CONFIG["paths"]["models_dir"]
OUTCOME = "moca_slope_5y"

data = pd.read_parquet(os.path.join(CONFIG["paths"]["processed_dir"], "analysis_dataset.parquet"))
cohorts = {"A": data[data["in_A"]].reset_index(drop=True), "B": data[data["in_B"]].reset_index(drop=True)}
assert len(cohorts["A"]) == 1147 and len(cohorts["B"]) == 435, "Cohort sizes differ from the reference analysis (check data release versions)"


def importance_groups(features):
    """Each original variable is its own group (indicator columns follow automatically,
    because the raw column is permuted before preprocessing); plus joint groups."""
    groups = {f: [f] for f in features if not f.startswith("Genetic_PRS_PC")}
    if "Genetic_PRS_PC1" in features:
        groups["ancestry PCs 1-5 (joint)"] = [f"Genetic_PRS_PC{i}" for i in range(1, 6)]
    if "log_asyn" in features and "META5_proxy_PGS" in features:
        groups["alpha-syn + PRS (joint)"] = ["log_asyn", "META5_proxy_PGS"]
    return groups


results = []
for set_name, features in FEATURE_SETS.items():
    df = cohorts[set_name[0]]
    for model_name in ["dummy", "ridge", "rf"]:
        groups = importance_groups(features) if (model_name == "ridge" and set_name in ["A_M0", "B_M3", "B_M4"]) else None
        res = run_nested_cv(df, features, OUTCOME, model_name, set_name, importance_groups=groups)
        results.append(res)
        s = summarise_performance(res)
        print(f"{set_name:5s} {model_name:6s} n={s['n']}  R2={s['r2_mean']:.3f} "
              f"[{s['r2_min']:.3f}, {s['r2_max']:.3f}]  RMSE={s['rmse_mean']:.3f}  "
              f"train R2={s['train_r2_mean']:.3f}", flush=True)

# ---------------------------------------------------------------------------
# Save participant-level predictions and fit information (git-ignored folders)
# ---------------------------------------------------------------------------
pd.concat([r["predictions"] for r in results]).to_parquet(os.path.join(PRED_DIR, "primary_oof_predictions.parquet"), index=False)
fit_info = pd.concat([r["fit_info"] for r in results])
fit_info.to_csv(os.path.join(MODEL_DIR, "primary_fit_info.csv"), index=False)

# ---------------------------------------------------------------------------
# Performance table
# ---------------------------------------------------------------------------
performance = pd.DataFrame([summarise_performance(r) for r in results]).round(4)
performance.to_csv(os.path.join(TABLES, "primary_performance.csv"), index=False)
print("\n", performance[["label", "model", "n", "r2_mean", "r2_min", "r2_max", "rmse_mean", "mae_mean",
                         "mean_error_mean", "calibration_slope_mean", "train_r2_mean",
                         "r2_of_repeat_averaged_predictions"]].to_string(index=False))

# Ridge alpha selection: how often at the grid boundaries?
alphas = RIDGE_GRID["model__alpha"]
ridge_fits = fit_info[fit_info["model"] == "ridge"]
alpha_table = ridge_fits.groupby("label")["alpha"].agg(
    median="median", min="min", max="max",
    n_at_lower_bound=lambda a: int((a == alphas.min()).sum()),
    n_at_upper_bound=lambda a: int((a == alphas.max()).sum())).reset_index()
alpha_table.to_csv(os.path.join(TABLES, "ridge_alpha_selection.csv"), index=False)
print("\nRidge alpha selection:\n", alpha_table.to_string(index=False))
rf_fits = fit_info[fit_info["model"] == "rf"]
rf_table = rf_fits.groupby("label")[["max_depth", "min_samples_leaf", "max_features"]].agg(lambda s: s.value_counts().to_dict())
rf_table.to_csv(os.path.join(TABLES, "rf_hyperparameter_selection.csv"))
print("\nRF selections:\n", rf_table.to_string())

# ---------------------------------------------------------------------------
# Incremental biomarker contribution (cohort B, paired participant bootstrap)
# ---------------------------------------------------------------------------
by_key = {(r["label"], r["model"]): r["predictions"] for r in results}
comparisons = [("B_M1", "B_M0", "alpha-syn vs reference", "primary"),
               ("B_M2", "B_M0", "PRS vs reference", "primary"),
               ("B_M3", "B_M0", "alpha-syn + PRS vs reference", "secondary"),
               ("B_M3", "B_M1", "PRS added to alpha-syn", "secondary"),
               ("B_M3", "B_M2", "alpha-syn added to PRS", "secondary"),
               ("B_M4", "B_M3", "APOE e4 + SAA added (exploratory)", "exploratory")]
rows = []
for model_name in ["ridge", "rf"]:
    for new, ref, description, tier in comparisons:
        out = paired_bootstrap(by_key[(ref, model_name)], by_key[(new, model_name)])
        rows.append({"model": model_name, "comparison": f"{new} vs {ref}", "description": description,
                     "tier": tier, **out})
increments = pd.DataFrame(rows).round(4)
increments.to_csv(os.path.join(TABLES, "incremental_biomarker_contribution.csv"), index=False)
print("\n", increments[["model", "comparison", "tier", "delta_r2", "delta_r2_ci95_low", "delta_r2_ci95_high",
                        "delta_rmse", "delta_mae", "prob_delta_r2_gt_0"]].to_string(index=False))

# Learner comparison within the same feature set (ridge vs RF, ridge vs dummy)
learner_rows = []
for set_name in FEATURE_SETS:
    for new, ref in [("ridge", "dummy"), ("rf", "dummy"), ("rf", "ridge")]:
        out = paired_bootstrap(by_key[(set_name, ref)], by_key[(set_name, new)])
        learner_rows.append({"feature_set": set_name, "comparison": f"{new} vs {ref}", **out})
pd.DataFrame(learner_rows).round(4).to_csv(os.path.join(TABLES, "learner_comparison.csv"), index=False)

# ---------------------------------------------------------------------------
# Ridge coefficients (standardised; stability over 25 outer fits)
# ---------------------------------------------------------------------------
coef_rows = []
for r in results:
    if r["model"] != "ridge":
        continue
    for feature, g in r["coefficients"].groupby("feature"):
        c = g["coef_std"]
        coef_rows.append({"label": r["label"], "feature": feature, "median_coef": c.median(),
                          "p2.5": c.quantile(0.025), "p97.5": c.quantile(0.975),
                          "pct_same_sign_as_median": 100 * ((c > 0) == (c.median() > 0)).mean()})
coefs = pd.DataFrame(coef_rows).round(4)
coefs.to_csv(os.path.join(TABLES, "ridge_coefficients.csv"), index=False)

imp = pd.concat([r["importance"] for r in results if "importance" in r])
importance = (imp.groupby(["label", "group"])["mse_increase"]
              .agg(mean="mean", sd="std", pct_folds_positive=lambda s: 100 * (s > 0).mean())
              .reset_index().sort_values(["label", "mean"], ascending=[True, False]).round(5))
importance.to_csv(os.path.join(TABLES, "permutation_importance.csv"), index=False)
for label in ["A_M0", "B_M3"]:
    print(f"\nTop permutation importance ({label}, ridge; increase in held-out MSE):")
    print(importance[importance["label"] == label].head(8).to_string(index=False))
