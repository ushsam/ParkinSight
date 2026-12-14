"""
modeling_utils.py — shared helpers for 05_train_evaluate.py and 06_sensitivity_and_figures.py

Contents
  * feature-set definitions and column types
  * build_pipeline():   preprocessing + model, all fitted inside training data only
  * run_nested_cv():    repeated nested CV using the saved outer folds
  * performance_by_repeat(), paired_bootstrap(): evaluation helpers
"""
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project_config import load_config

CONFIG = load_config()
SEED = CONFIG["reproducibility"]["random_seed"]
N_WORKERS = CONFIG["compute"]["max_cpu_workers"]
N_REPEATS, N_FOLDS = 5, 5

# ---------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------
CLINICAL = CONFIG["scientific"]["clinical_predictors"]
ADJUST = CONFIG["scientific"]["adjustment_covariates_matched"]          # PC1-5 + hemohi
FEATURE_SETS = {
    "A_M0": CLINICAL,
    "B_M0": CLINICAL + ADJUST,
    "B_M1": CLINICAL + ADJUST + ["log_asyn"],
    "B_M2": CLINICAL + ADJUST + ["META5_proxy_PGS"],
    "B_M3": CLINICAL + ADJUST + ["log_asyn", "META5_proxy_PGS"],
    "B_M4": CLINICAL + ADJUST + ["log_asyn", "META5_proxy_PGS", "APOE_e4", "saa_status"],
}
# Binary 0/1 variables (coding verified in 04_prepare_cohorts.py)
BINARY = ["SEX", "PDTRTMNT", "LRRK2_carrier", "GBA_carrier", "hemohi"]
# Nominal categorical variables (one-hot; 'not_measured' is an explicit level)
CATEGORICAL = ["saa_status"]
# Everything else is treated as continuous / ordinal-score (sum scores, counts, APOE e4 allele count)

# ---------------------------------------------------------------------------
# Models and compact hyperparameter grids
# ---------------------------------------------------------------------------
# Ridge alpha: 15 log-spaced values 1e-2 ... 1e5. With standardised features and
# n ~ 350-900, alpha ~ n shrinks coefficients strongly; 1e5 is effectively the
# intercept-only model, so the grid spans "almost OLS" to "almost mean-only".
RIDGE_GRID = {"model__alpha": np.logspace(-2, 5, 15)}
# Random forest: tree depth, minimum leaf size and feature-sampling fraction.
# An initial narrower grid (depth 3/5/8, leaf 10/30, features 0.33/0.67) selected its
# boundary values in most inner-CV searches, so the grid was widened in both directions.
# That decision used inner-CV selections only (never outer test performance).
RF_GRID = {"model__max_depth": [4, 8, 16],
           "model__min_samples_leaf": [3, 10, 30],
           "model__max_features": [0.33, 0.67, 1.0]}


def build_pipeline(features, model_name):
    """Preprocessing + model. Every step is fitted on the training data it is given."""
    scale = model_name == "ridge"
    continuous = [c for c in features if c not in BINARY + CATEGORICAL]
    binary = [c for c in features if c in BINARY]
    categorical = [c for c in features if c in CATEGORICAL]

    transformers = []
    cont_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    bin_steps = [("impute", SimpleImputer(strategy="most_frequent", add_indicator=True))]
    if scale:
        cont_steps.append(("scale", StandardScaler()))
        bin_steps.append(("scale", StandardScaler()))
    transformers.append(("continuous", Pipeline(cont_steps), continuous))
    if binary:
        transformers.append(("binary", Pipeline(bin_steps), binary))
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    preprocessor = ColumnTransformer(transformers, verbose_feature_names_out=False)

    if model_name == "ridge":
        model = Ridge()
    elif model_name == "rf":
        model = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1)
    else:
        model = DummyRegressor(strategy="mean")
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def grouped_permutation_importance(pipeline, X_test, y_test, groups, n_permutations, rng):
    """Increase in held-out MSE when the columns of each group are permuted together."""
    base_mse = mean_squared_error(y_test, pipeline.predict(X_test))
    result = {}
    for group_name, cols in groups.items():
        increases = []
        for _ in range(n_permutations):
            X_perm = X_test.copy()
            order = rng.permutation(len(X_perm))
            X_perm[cols] = X_test[cols].to_numpy()[order]
            increases.append(mean_squared_error(y_test, pipeline.predict(X_perm)) - base_mse)
        result[group_name] = float(np.mean(increases))
    return result


def _fit_one_outer_fold(df, features, outcome, model_name, repeat, fold, importance_groups):
    fold_col = f"repeat_{repeat}"
    train = df[df[fold_col] != fold]
    test = df[df[fold_col] == fold]
    assert set(train["PATNO"]).isdisjoint(test["PATNO"])
    X_train, y_train = train[features], train[outcome].to_numpy()
    X_test, y_test = test[features], test[outcome].to_numpy()

    pipeline = build_pipeline(features, model_name)
    inner_cv = KFold(n_splits=5, shuffle=True, random_state=SEED + 100 * repeat + fold)
    if model_name == "dummy":
        fitted = pipeline.fit(X_train, y_train)
        best_params = {}
    else:
        grid = RIDGE_GRID if model_name == "ridge" else RF_GRID
        # Inner CV sees ONLY the outer-training participants.
        search = GridSearchCV(pipeline, grid, cv=inner_cv, scoring="neg_mean_squared_error", n_jobs=1)
        search.fit(X_train, y_train)
        fitted = search.best_estimator_
        best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}

    out = {
        "predictions": pd.DataFrame({"PATNO": test["PATNO"].to_numpy(), "repeat": repeat, "fold": fold,
                                     "observed": y_test, "predicted": fitted.predict(X_test)}),
        "fit_info": {"repeat": repeat, "fold": fold, "n_train": len(train), "n_test": len(test),
                     "train_r2": r2_score(y_train, fitted.predict(X_train)),
                     "test_r2_fold": r2_score(y_test, fitted.predict(X_test)), **best_params},
    }
    if model_name == "ridge":
        names = fitted.named_steps["preprocess"].get_feature_names_out()
        out["coefficients"] = pd.DataFrame({"feature": names, "coef_std": fitted.named_steps["model"].coef_,
                                            "repeat": repeat, "fold": fold})
    if importance_groups:
        rng = np.random.default_rng(SEED + 1000 * repeat + fold)
        imp = grouped_permutation_importance(fitted, X_test, y_test, importance_groups, 10, rng)
        out["importance"] = pd.DataFrame({"group": list(imp), "mse_increase": list(imp.values()),
                                          "repeat": repeat, "fold": fold})
    return out


def run_nested_cv(df, features, outcome, model_name, label, importance_groups=None):
    """Repeated nested CV (5 repeats x 5 outer folds, inner 5-fold tuning) on the saved folds."""
    tasks = [(r, f) for r in range(1, N_REPEATS + 1) for f in range(N_FOLDS)]
    results = Parallel(n_jobs=min(N_WORKERS, len(tasks)))(
        delayed(_fit_one_outer_fold)(df, features, outcome, model_name, r, f, importance_groups) for r, f in tasks)
    predictions = pd.concat([r["predictions"] for r in results], ignore_index=True)
    # Each participant must have exactly one outer prediction per repeat.
    counts = predictions.groupby(["PATNO", "repeat"]).size()
    assert (counts == 1).all() and predictions["PATNO"].nunique() == len(df)
    assert len(predictions) == N_REPEATS * len(df)
    out = {"label": label, "model": model_name, "predictions": predictions.assign(label=label, model=model_name),
           "fit_info": pd.DataFrame([r["fit_info"] for r in results]).assign(label=label, model=model_name)}
    if model_name == "ridge":
        out["coefficients"] = pd.concat([r["coefficients"] for r in results]).assign(label=label)
    if importance_groups:
        out["importance"] = pd.concat([r["importance"] for r in results]).assign(label=label)
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def performance_by_repeat(predictions):
    """Pooled out-of-fold metrics within each repeat (each participant once per repeat)."""
    rows = []
    for repeat, g in predictions.groupby("repeat"):
        y, p = g["observed"].to_numpy(), g["predicted"].to_numpy()
        if np.std(p) > 1e-12:
            cal_slope, cal_intercept = np.polyfit(p, y, 1)     # regress observed on predicted
        else:
            cal_slope, cal_intercept = np.nan, np.nan
        rows.append({"repeat": repeat, "r2": r2_score(y, p), "rmse": np.sqrt(mean_squared_error(y, p)),
                     "mae": mean_absolute_error(y, p), "mean_error": np.mean(p - y),
                     "calibration_slope": cal_slope, "calibration_intercept": cal_intercept})
    return pd.DataFrame(rows)


def summarise_performance(result):
    per_repeat = performance_by_repeat(result["predictions"])
    summary = {"label": result["label"], "model": result["model"],
               "n": result["predictions"]["PATNO"].nunique()}
    for metric in ["r2", "rmse", "mae", "mean_error", "calibration_slope", "calibration_intercept"]:
        summary[f"{metric}_mean"] = per_repeat[metric].mean()
        summary[f"{metric}_min"] = per_repeat[metric].min()
        summary[f"{metric}_max"] = per_repeat[metric].max()
    # Secondary: R2 of each participant's prediction averaged over the 5 repeats (labelled separately)
    avg = result["predictions"].groupby("PATNO").agg(observed=("observed", "first"), predicted=("predicted", "mean"))
    summary["r2_of_repeat_averaged_predictions"] = r2_score(avg["observed"], avg["predicted"])
    summary["train_r2_mean"] = result["fit_info"]["train_r2"].mean()
    return summary


def participant_errors(predictions):
    """Per participant: squared and absolute error averaged over the 5 repeats."""
    p = predictions.assign(sq=lambda d: (d["predicted"] - d["observed"]) ** 2,
                           ab=lambda d: (d["predicted"] - d["observed"]).abs())
    return p.groupby("PATNO").agg(observed=("observed", "first"), sq=("sq", "mean"), ab=("ab", "mean"))


def paired_bootstrap(pred_ref, pred_new, n_boot=2000, seed=SEED):
    """
    Estimand: difference between two modelling procedures in expected out-of-fold
    prediction error in this cohort, where each participant's error is first averaged
    over the 5 CV repeats. Participants (not prediction rows) are resampled, keeping
    both models' errors for a participant together (paired).
      delta_r2   = R2_new - R2_ref, with R2 = 1 - mean(sq error) / mean((y - ybar)^2)
      delta_rmse = RMSE_new - RMSE_ref ; delta_mae = MAE_new - MAE_ref
    Positive delta_r2 / negative delta_rmse => the new model predicts better.
    Does NOT capture variability from re-running the whole training procedure.
    """
    e_ref, e_new = participant_errors(pred_ref), participant_errors(pred_new)
    assert e_ref.index.equals(e_new.index), "Comparisons require identical participants"
    y = e_ref["observed"].to_numpy()
    sq_ref, sq_new = e_ref["sq"].to_numpy(), e_new["sq"].to_numpy()
    ab_ref, ab_new = e_ref["ab"].to_numpy(), e_new["ab"].to_numpy()

    def stats(idx):
        var_y = np.mean((y[idx] - y[idx].mean()) ** 2)
        return ((np.mean(sq_ref[idx]) - np.mean(sq_new[idx])) / var_y,
                np.sqrt(np.mean(sq_new[idx])) - np.sqrt(np.mean(sq_ref[idx])),
                np.mean(ab_new[idx]) - np.mean(ab_ref[idx]))

    point = stats(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    boots = np.array([stats(rng.integers(0, len(y), len(y))) for _ in range(n_boot)])
    out = {"n": len(y)}
    for i, name in enumerate(["delta_r2", "delta_rmse", "delta_mae"]):
        out[name] = point[i]
        out[f"{name}_ci95_low"], out[f"{name}_ci95_high"] = np.percentile(boots[:, i], [2.5, 97.5])
    out["delta_r2_ci97.5_low"], out["delta_r2_ci97.5_high"] = np.percentile(boots[:, 0], [1.25, 98.75])
    out["prob_delta_r2_gt_0"] = float(np.mean(boots[:, 0] > 0))
    return out
