"""
06_sensitivity_and_figures.py  — targeted sensitivity analyses + summary figure

Ridge only (primary learner), same saved outer folds, inner 5-fold tuning.
  S1  Baseline-MoCA coupling (participants eligible for a slope WITHOUT the BL record):
        S1a primary outcome, BL MoCA as predictor      (reference on the shared subset)
        S1b no-BL slope,    BL MoCA as predictor      (effect of changing the OUTCOME)
        S1c no-BL slope,    BL MoCA removed           (effect of also removing the PREDICTOR)
        S1d primary outcome, BL MoCA removed          (effect of removing the PREDICTOR only)
  S2  Stricter eligibility: >= 4 MoCA spanning >= 3 y (M0-M3)
  S3a CSF alpha-syn without high-haemoglobin samples (hemohi == 0): M1 vs M0
  S3b PRS within inferred-EUR participants (PCs retained): M2 vs M0

Then the two-panel report figure from primary + sensitivity tables.

Inputs : data/processed/analysis_dataset.parquet, results/predictions/primary_oof_predictions.parquet,
         results/tables/primary_performance.csv, incremental_biomarker_contribution.csv
Outputs: results/tables/sensitivity_performance.csv, sensitivity_increments.csv
         figures/final_figure_performance_increments.(pdf|png)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modeling_utils import CONFIG, FEATURE_SETS, paired_bootstrap, run_nested_cv, summarise_performance

TABLES = CONFIG["paths"]["tables_dir"]
FIGS = CONFIG["paths"]["figures_dir"]
data = pd.read_parquet(os.path.join(CONFIG["paths"]["processed_dir"], "analysis_dataset.parquet"))
A = data[data["in_A"]].reset_index(drop=True)
B = data[data["in_B"]].reset_index(drop=True)


def without_moca(features):
    return [f for f in features if f != "moca"]


perf_rows, inc_rows = [], []


def run(df, set_name, features, outcome, analysis):
    res = run_nested_cv(df, features, outcome, "ridge", set_name)
    s = summarise_performance(res)
    perf_rows.append({"analysis": analysis, "feature_set": set_name, "outcome": outcome, **s})
    print(f"{analysis:40s} {set_name:12s} n={s['n']:4d} R2={s['r2_mean']:.3f} [{s['r2_min']:.3f},{s['r2_max']:.3f}]", flush=True)
    return res["predictions"]


def increment(analysis, preds_ref, preds_new, label):
    out = paired_bootstrap(preds_ref, preds_new)
    inc_rows.append({"analysis": analysis, "comparison": label, **out})


# ---------------- S1: coupling ------------------------------------------------
for cohort_name, df_full in [("A", A), ("B", B)]:
    df = df_full[df_full["eligible_S1"]].reset_index(drop=True)
    sets = ["A_M0"] if cohort_name == "A" else ["B_M0", "B_M1", "B_M2", "B_M3"]
    preds = {}
    for set_name in sets:
        f = FEATURE_SETS[set_name]
        preds[("S1a", set_name)] = run(df, set_name, f, "moca_slope_5y", f"S1a {cohort_name}: primary slope, shared subset")
        preds[("S1b", set_name)] = run(df, set_name, f, "moca_slope_5y_noBL", f"S1b {cohort_name}: no-BL slope")
        if set_name in ["A_M0", "B_M0"]:
            run(df, set_name + "-moca", without_moca(f), "moca_slope_5y_noBL", f"S1c {cohort_name}: no-BL slope, no BL MoCA")
            run(df, set_name + "-moca", without_moca(f), "moca_slope_5y", f"S1d {cohort_name}: primary slope, no BL MoCA")
    if cohort_name == "B":
        for variant in ["S1a", "S1b"]:
            for new in ["B_M1", "B_M2", "B_M3"]:
                increment(f"{variant} B", preds[(variant, "B_M0")], preds[(variant, new)], f"{new} vs B_M0")

# ---------------- S2: stricter eligibility ------------------------------------
for cohort_name, df_full in [("A", A), ("B", B)]:
    df = df_full[df_full["eligible_S2"]].reset_index(drop=True)
    sets = ["A_M0"] if cohort_name == "A" else ["B_M0", "B_M1", "B_M2", "B_M3"]
    preds = {s: run(df, s, FEATURE_SETS[s], "moca_slope_5y", f"S2 {cohort_name}: >=4 obs, >=3 y") for s in sets}
    if cohort_name == "B":
        for new in ["B_M1", "B_M2", "B_M3"]:
            increment("S2 B", preds["B_M0"], preds[new], f"{new} vs B_M0")

# ---------------- S3: biomarker-specific robustness ----------------------------
df = B[B["hemohi"] == 0].reset_index(drop=True)
features_no_hb = {s: [f for f in FEATURE_SETS[s] if f != "hemohi"] for s in ["B_M0", "B_M1"]}   # constant after restriction
p0 = run(df, "B_M0", features_no_hb["B_M0"], "moca_slope_5y", "S3a B: hemohi == 0")
p1 = run(df, "B_M1", features_no_hb["B_M1"], "moca_slope_5y", "S3a B: hemohi == 0")
increment("S3a B: hemohi == 0", p0, p1, "B_M1 vs B_M0")

df = B[B["Genetic_PRS_InfPop"] == "EUR"].reset_index(drop=True)
p0 = run(df, "B_M0", FEATURE_SETS["B_M0"], "moca_slope_5y", "S3b B: inferred EUR")
p2 = run(df, "B_M2", FEATURE_SETS["B_M2"], "moca_slope_5y", "S3b B: inferred EUR")
increment("S3b B: inferred EUR", p0, p2, "B_M2 vs B_M0")

sens_perf = pd.DataFrame(perf_rows).round(4)
sens_perf.to_csv(os.path.join(TABLES, "sensitivity_performance.csv"), index=False)
sens_inc = pd.DataFrame(inc_rows).round(4)
sens_inc.to_csv(os.path.join(TABLES, "sensitivity_increments.csv"), index=False)
print("\n", sens_inc[["analysis", "comparison", "n", "delta_r2", "delta_r2_ci95_low", "delta_r2_ci95_high"]].to_string(index=False))

# ---------------- Figure ---------------------------------------------------------
perf = pd.read_csv(os.path.join(TABLES, "primary_performance.csv"))
inc = pd.read_csv(os.path.join(TABLES, "incremental_biomarker_contribution.csv"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"], "font.size": 8})
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), gridspec_kw={"width_ratios": [1.15, 1]})

ax = axes[0]
set_order = ["A_M0", "B_M0", "B_M1", "B_M2", "B_M3", "B_M4"]
set_labels = ["A: clin.\n(n=1147)", "B: M0\nclin.", "B: M1\n+α-syn", "B: M2\n+PRS", "B: M3\n+both", "B: M4\n+APOE,SAA"]
colors = {"dummy": "#9e9e9e", "ridge": "#1f4e79", "rf": "#d07c2a"}
names = {"dummy": "Mean only", "ridge": "Ridge", "rf": "Random forest"}
for k, model in enumerate(["dummy", "ridge", "rf"]):
    sub = perf[perf["model"] == model].set_index("label").loc[set_order]
    x = np.arange(len(set_order)) + (k - 1) * 0.25
    ax.errorbar(x, sub["r2_mean"], yerr=[sub["r2_mean"] - sub["r2_min"], sub["r2_max"] - sub["r2_mean"]],
                fmt="o", ms=3.5, capsize=2, color=colors[model], label=names[model])
ax.axhline(0, color="k", lw=0.6)
ax.axvline(0.5, color="grey", lw=0.5, ls=":")
ax.set_xticks(np.arange(len(set_order)))
ax.set_xticklabels(set_labels, fontsize=6.5)
ax.set_ylabel("Out-of-fold R²")
ax.set_title("A. Predictive performance (5×5 nested CV)", fontsize=8.5, loc="left")
ax.legend(fontsize=6.5, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.07))

ax = axes[1]
rows = [("B_M1 vs B_M0", "+α-syn"), ("B_M2 vs B_M0", "+PRS"), ("B_M3 vs B_M0", "+both"),
        ("B_M4 vs B_M3", "+APOE,SAA\n(vs M3)")]
ridge_inc = inc[inc["model"] == "ridge"].set_index("comparison")
rf_inc = inc[inc["model"] == "rf"].set_index("comparison")
y = np.arange(len(rows))[::-1]
for offset, table, model in [(0.12, ridge_inc, "ridge"), (-0.12, rf_inc, "rf")]:
    d = table.loc[[r[0] for r in rows]]
    ax.errorbar(d["delta_r2"], y + offset, xerr=[d["delta_r2"] - d["delta_r2_ci95_low"], d["delta_r2_ci95_high"] - d["delta_r2"]],
                fmt="o", ms=3.5, capsize=2, color=colors[model], label=names[model])
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(y)
ax.set_yticklabels([r[1] for r in rows], fontsize=7)
ax.set_xlabel("ΔR² vs reference (95% bootstrap CI)")
ax.set_title("B. Incremental value, cohort B (n=435)", fontsize=8.5, loc="left")
ax.legend(fontsize=6.5, frameon=False, loc="lower right")
fig.tight_layout()
for ext in ["pdf", "png"]:
    fig.savefig(os.path.join(FIGS, f"final_figure_performance_increments.{ext}"), dpi=300)
print("Figure saved.")
