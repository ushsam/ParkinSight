"""
03_eda.py  — focused exploratory data analysis

Run after 01_inventory.py and 02_assign_cv_folds.py.

Scope (deliberately limited):
  A. Cohort composition and biomarker availability by cohort
  B. Longitudinal MoCA: validity, visits, timing, follow-up, ceiling/floor,
     practice effect, mean trajectories, dropout, and RELIABILITY of
     participant-level OLS slopes under alternative inclusion criteria
  C. Alpha-synuclein (CSF ELISA concentration, SAA status, haemoglobin flag)
  D. PRS versions, ancestry labels / PCs and their relation to PRS
  E. Candidate baseline clinical predictors: missingness, ranges, collinearity
  F. Proteomics overlap with the PD cohort
  G. Attrition table and selection-bias comparison

Predictor-OUTCOME associations are NOT explored (feature sets are prespecified;
the only exception is baseline MoCA vs slope, which is examined because it is a
property of how the outcome is constructed — mathematical coupling).

Outputs: results/tables/eda_*.csv, figures/eda_*.png (aggregate only).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project_config import load_config

config = load_config()
INTERIM = config["paths"]["interim_dir"]
TABLES = config["paths"]["tables_dir"]
FIGS = config["paths"]["figures_dir"]


def save_table(df, name):
    df.to_csv(os.path.join(TABLES, f"{name}.csv"), index=False)
    print(f"\n=== {name} ===\n{df.to_string(index=False)}")


curated = pd.read_parquet(os.path.join(INTERIM, "raw_curated.parquet"))
dictionary = pd.read_parquet(os.path.join(INTERIM, "raw_curated_dictionary.parquet"))
prs9001 = pd.read_parquet(os.path.join(INTERIM, "raw_prs_pcs_9001.parquet"))
csf = pd.read_parquet(os.path.join(INTERIM, "raw_csf_olink.parquet"), columns=["PATNO", "EVENT_ID"])
plasma = pd.read_parquet(os.path.join(INTERIM, "raw_plasma_olink.parquet"), columns=["PATNO", "EVENT_ID"])

COHORT_NAMES = {1: "PD", 2: "Healthy control", 3: "SWEDD", 4: "Prodromal"}
curated["cohort_name"] = curated["COHORT"].map(COHORT_NAMES)

# Code lists in the dictionary span several rows (Variable only on the first row).
dictionary["Variable"] = dictionary["Variable"].ffill()
for var in ["CSFSAA", "CSFSAA_assay", "hemohi", "SEX", "rem", "PDTRTMNT"]:
    codes = dictionary.loc[dictionary["Variable"] == var, ["Code", "Decode"]]
    print(f"Dictionary codes for {var}: {codes.values.tolist()}")

# ---------------------------------------------------------------------------
# Baseline table: one row per participant (EVENT_ID == 'BL').
# Validate uniqueness explicitly instead of assuming it.
# ---------------------------------------------------------------------------
baseline = curated[curated["EVENT_ID"] == "BL"].copy()
assert baseline["PATNO"].is_unique, "More than one BL row for some participant"
n_without_bl = curated["PATNO"].nunique() - baseline["PATNO"].nunique()
print(f"Participants without a BL row: {n_without_bl}")

# ---------------------------------------------------------------------------
# B0. MoCA long table and time since baseline
# Elapsed time = age_at_visit - age_at_visit at BL. age_at_visit is derived from
# exact dates (INFODT - BIRTHDT, day resolution), whereas visit_date is month/year.
# ---------------------------------------------------------------------------
moca_long = curated.loc[curated["moca"].notna(),
                        ["PATNO", "EVENT_ID", "YEAR", "age_at_visit", "moca", "COHORT"]].copy()
bl_age = baseline.set_index("PATNO")["age_at_visit"]
moca_long["years_from_bl"] = moca_long["age_at_visit"] - moca_long["PATNO"].map(bl_age)

validity = pd.DataFrame([
    {"check": "MoCA records (non-missing)", "value": len(moca_long)},
    {"check": "MoCA outside 0-30", "value": int(((moca_long["moca"] < 0) | (moca_long["moca"] > 30)).sum())},
    {"check": "MoCA non-integer", "value": int((moca_long["moca"] % 1 != 0).sum())},
    {"check": "MoCA records lacking a BL row (no time origin)", "value": int(moca_long["years_from_bl"].isna().sum())},
    {"check": "MoCA records before BL (years_from_bl < -0.05)", "value": int((moca_long["years_from_bl"] < -0.05).sum())},
    {"check": "Participants with two MoCA records <0.1 y apart", "value": int(
        moca_long.sort_values(["PATNO", "years_from_bl"]).groupby("PATNO")["years_from_bl"].diff().lt(0.1).groupby(moca_long["PATNO"]).any().sum())},
    {"check": "MoCA records at unscheduled visits (ST/PW)", "value": int(moca_long["EVENT_ID"].isin(["ST", "PW"]).sum())},
    {"check": "Median |actual - nominal year| (years)", "value": round(float((moca_long["years_from_bl"] - moca_long["YEAR"]).abs().median()), 3)},
    {"check": "95th pct |actual - nominal year| (years)", "value": round(float((moca_long["years_from_bl"] - moca_long["YEAR"]).abs().quantile(0.95)), 3)},
])
save_table(validity, "eda_moca_validity")
# Keep only records with a valid time origin, at/after BL.
moca_long = moca_long[moca_long["years_from_bl"].notna() & (moca_long["years_from_bl"] >= -0.05)]
moca_long["years_from_bl"] = moca_long["years_from_bl"].clip(lower=0)

# Per-participant follow-up summary (all available MoCA)
followup = moca_long.groupby("PATNO").agg(n_moca=("moca", "size"),
                                          followup_years=("years_from_bl", "max"))

# ---------------------------------------------------------------------------
# A. Cohort composition and availability
# ---------------------------------------------------------------------------
baseline = baseline.join(followup, on="PATNO")
csf_bl = set(csf.loc[csf["EVENT_ID"] == "BL", "PATNO"])
plasma_bl = set(plasma.loc[plasma["EVENT_ID"] == "BL", "PATNO"])
baseline["has_asyn_bl"] = baseline["asyn"].notna()
baseline["has_saa_bl"] = baseline["CSFSAA"].notna()
baseline["has_pgs"] = baseline["META5_proxy_PGS"].notna()
baseline["has_9001_pcs"] = baseline["PATNO"].isin(prs9001["PATNO"])
baseline["has_csf_olink_bl"] = baseline["PATNO"].isin(csf_bl)
baseline["has_plasma_olink_bl"] = baseline["PATNO"].isin(plasma_bl)

composition = baseline.groupby("cohort_name").agg(
    n=("PATNO", "size"),
    age_mean=("age_at_visit", "mean"), age_sd=("age_at_visit", "std"),
    pct_male=("SEX", lambda s: 100 * (s == 1).mean()),
    educ_mean=("EDUCYRS", "mean"),
    bl_moca_mean=("moca", "mean"), bl_moca_sd=("moca", "std"),
    bl_updrs3_mean=("updrs3_score", "mean"),
    duration_yrs_median=("duration_yrs", "median"),
    median_n_moca=("n_moca", "median"),
    median_followup_yrs=("followup_years", "median"),
    pct_enroll_phase2=("enroll_phase", lambda s: 100 * (s == 2).mean()),
    pct_asyn_bl=("has_asyn_bl", lambda s: 100 * s.mean()),
    pct_saa_bl=("has_saa_bl", lambda s: 100 * s.mean()),
    pct_pgs=("has_pgs", lambda s: 100 * s.mean()),
    pct_9001_pcs=("has_9001_pcs", lambda s: 100 * s.mean()),
    n_csf_olink_bl=("has_csf_olink_bl", "sum"),
    n_plasma_olink_bl=("has_plasma_olink_bl", "sum"),
).round(2).reset_index()
save_table(composition, "eda_cohort_composition")

pd_bl = baseline[baseline["COHORT"] == 1].copy()
pd_subgroups = pd_bl["subgroup"].value_counts().rename_axis("PD subgroup").reset_index(name="n")
save_table(pd_subgroups, "eda_pd_subgroups")
pd_by_phase = pd_bl.groupby("enroll_phase").agg(
    n=("PATNO", "size"), pct_treated_at_bl=("PDTRTMNT", lambda s: 100 * (s == 1).mean()),
    duration_yrs_median=("duration_yrs", "median"), bl_moca_mean=("moca", "mean"),
    median_followup_yrs=("followup_years", "median"), pct_asyn_bl=("has_asyn_bl", lambda s: 100 * s.mean()),
    pct_pgs=("has_pgs", lambda s: 100 * s.mean())).round(2).reset_index()
save_table(pd_by_phase, "eda_pd_by_enrollment_phase")

# ---------------------------------------------------------------------------
# B1. Mean MoCA by nominal year, and among PD with >=5 years follow-up
#     (a fixed group, so the curve is not distorted by dropout)
# ---------------------------------------------------------------------------
moca_long["cohort_name"] = moca_long["COHORT"].map(COHORT_NAMES)
by_year = (moca_long[moca_long["YEAR"] <= 10]
           .groupby(["cohort_name", "YEAR"])["moca"].agg(["size", "mean", "std"]).reset_index())
by_year["se"] = by_year["std"] / np.sqrt(by_year["size"])
save_table(by_year.round(3), "eda_moca_mean_by_year")

pd_long = moca_long[moca_long["COHORT"] == 1]
pd_completers = followup.index[(followup["followup_years"] >= 5)].intersection(pd_bl["PATNO"])
fixed_group = (pd_long[pd_long["PATNO"].isin(pd_completers) & (pd_long["YEAR"] <= 5)]
               .groupby("YEAR")["moca"].agg(["size", "mean", "std"]).reset_index())
save_table(fixed_group.round(3), "eda_moca_pd_fixed_group_5y")

# Practice effect / early change: BL -> year 1 change by cohort
wide = moca_long[moca_long["YEAR"].isin([0, 1])].pivot_table(index="PATNO", columns="YEAR", values="moca")
wide = wide.dropna().join(baseline.set_index("PATNO")["cohort_name"])
change_y1 = (wide[1] - wide[0]).groupby(wide["cohort_name"]).agg(["size", "mean", "std"]).round(3).reset_index()
change_y1.columns = ["cohort", "n", "mean_change_bl_to_y1", "sd"]
save_table(change_y1, "eda_moca_change_bl_to_year1")

# Ceiling / floor at baseline (PD)
ceiling = pd.DataFrame([{
    "group": name,
    "n": len(df), "pct_bl_moca_30": round(100 * (df["moca"] == 30).mean(), 1),
    "pct_bl_moca_ge_28": round(100 * (df["moca"] >= 28).mean(), 1),
    "pct_bl_moca_lt_26": round(100 * (df["moca"] < 26).mean(), 1),
    "pct_bl_moca_lt_21": round(100 * (df["moca"] < 21).mean(), 1),
    "min": df["moca"].min(), "median": df["moca"].median()}
    for name, df in [("PD", pd_bl.dropna(subset=["moca"])),
                     ("Healthy control", baseline[(baseline["COHORT"] == 2) & baseline["moca"].notna()])]])
save_table(ceiling, "eda_moca_baseline_ceiling_floor")

# ---------------------------------------------------------------------------
# B2. Participant-level OLS slopes and their reliability under alternative rules
#
# slope_i = OLS coefficient of MoCA on years since baseline (points/year).
# Reliability = share of between-person slope variance that is "true" variance:
#   observed var(slope) = true var + average sampling variance,
#   sampling variance_i = sigma^2 / sum_j (t_ij - mean t_i)^2,
#   sigma^2 = pooled within-person residual variance (participants with >=3 points).
# Reliability near 1 = slopes mostly signal; near 0 = mostly measurement noise.
# ---------------------------------------------------------------------------
def compute_slopes(long_df, max_years=None, exclude_baseline=False):
    df = long_df
    if max_years is not None:
        df = df[df["years_from_bl"] <= max_years + 0.25]   # +3 months visit tolerance
    if exclude_baseline:
        df = df[df["EVENT_ID"] != "BL"]
    rows = []
    for patno, g in df.groupby("PATNO"):
        t = g["years_from_bl"].to_numpy()
        y = g["moca"].to_numpy()
        n = len(t)
        sxx = ((t - t.mean()) ** 2).sum()
        if n < 2 or sxx == 0:
            continue
        slope = ((t - t.mean()) * (y - y.mean())).sum() / sxx
        intercept = y.mean() - slope * t.mean()
        rss = ((y - intercept - slope * t) ** 2).sum()
        rows.append({"PATNO": patno, "n_obs": n, "span_years": t.max() - t.min(),
                     "slope": slope, "sxx": sxx, "rss": rss})
    return pd.DataFrame(rows)


def summarise_scenario(slopes, label, min_obs, min_span):
    s = slopes[(slopes["n_obs"] >= min_obs) & (slopes["span_years"] >= min_span)].copy()
    ge3 = s[s["n_obs"] >= 3]
    sigma2 = ge3["rss"].sum() / (ge3["n_obs"] - 2).sum() if len(ge3) else np.nan
    sampling_var = sigma2 / s["sxx"]
    reliability = 1 - sampling_var.mean() / s["slope"].var()
    bl_moca = s["PATNO"].map(pd_bl.set_index("PATNO")["moca"])
    return {"scenario": label, "min_obs": min_obs, "min_span_years": min_span, "n": len(s),
            "median_n_obs": s["n_obs"].median(), "median_span_years": round(s["span_years"].median(), 2),
            "slope_mean": round(s["slope"].mean(), 3), "slope_sd": round(s["slope"].std(), 3),
            "slope_median": round(s["slope"].median(), 3),
            "pct_slope_negative": round(100 * (s["slope"] < 0).mean(), 1),
            "within_person_residual_sd": round(np.sqrt(sigma2), 3),
            "reliability": round(reliability, 3),
            # Pearson r between baseline MoCA and slope (participants with a BL MoCA).
            # Strongly negative r when BL is part of the slope = mathematical coupling /
            # regression to the mean.
            "r_baseline_moca_vs_slope": round(pd.Series(bl_moca.to_numpy()).corr(pd.Series(s["slope"].to_numpy())), 3)}


pd_long_bl = pd_long[pd_long["PATNO"].isin(pd_bl["PATNO"])]
slope_sets = {
    "all follow-up, incl. BL": compute_slopes(pd_long_bl),
    "window 0-5 y, incl. BL": compute_slopes(pd_long_bl, max_years=5),
    "window 0-4 y, incl. BL": compute_slopes(pd_long_bl, max_years=4),
    "window 0-5 y, excl. BL": compute_slopes(pd_long_bl, max_years=5, exclude_baseline=True),
}
scenario_rows = []
for label, slopes in slope_sets.items():
    for min_obs in [2, 3, 4]:
        for min_span in [1, 2, 3]:
            scenario_rows.append(summarise_scenario(slopes, label, min_obs, min_span))
scenarios = pd.DataFrame(scenario_rows)
save_table(scenarios, "eda_outcome_slope_scenarios_pd")

# ---------------------------------------------------------------------------
# B3. Dropout: among PD who could have had >=5 y follow-up (enrolment phase 1),
#     compare baseline features of those with vs without >=5 y MoCA follow-up.
# ---------------------------------------------------------------------------
phase1 = pd_bl[pd_bl["enroll_phase"] == 1].copy()
phase1["followup_ge5"] = phase1["followup_years"] >= 5
dropout = phase1.groupby("followup_ge5")[["age_at_visit", "moca", "updrs3_score", "duration_yrs", "EDUCYRS"]].mean().round(2)
dropout.insert(0, "n", phase1.groupby("followup_ge5").size())
dropout = dropout.reset_index()
save_table(dropout, "eda_dropout_pd_phase1")

# ---------------------------------------------------------------------------
# C. Alpha-synuclein
# ---------------------------------------------------------------------------
asyn_rows = []
for cohort, g in baseline.groupby("cohort_name"):
    asyn_rows.append({"cohort": cohort, "n_bl": len(g), "n_asyn_bl": int(g["asyn"].notna().sum()),
                      "n_asyn_any_visit": int(curated.loc[(curated["cohort_name"] == cohort) & curated["asyn"].notna(), "PATNO"].nunique()),
                      "n_saa_bl": int(g["CSFSAA"].notna().sum()),
                      "pct_saa_positive_bl(code1)": round(100 * (g["CSFSAA"] == 1).sum() / max(g["CSFSAA"].notna().sum(), 1), 1),
                      "n_hemohi_bl": int(g["hemohi"].notna().sum())})
save_table(pd.DataFrame(asyn_rows), "eda_asyn_availability_by_cohort")

pd_asyn = pd_bl[pd_bl["asyn"].notna()]
asyn_dist = pd.DataFrame([{
    "group": "PD baseline", "n": len(pd_asyn),
    "min": pd_asyn["asyn"].min(), "p25": pd_asyn["asyn"].quantile(.25), "median": pd_asyn["asyn"].median(),
    "p75": pd_asyn["asyn"].quantile(.75), "max": pd_asyn["asyn"].max(),
    "skew_raw": round(pd_asyn["asyn"].skew(), 2), "skew_log": round(np.log(pd_asyn["asyn"]).skew(), 2),
    "n_nonpositive": int((pd_asyn["asyn"] <= 0).sum()),
    "pct_enroll_phase1": round(100 * (pd_asyn["enroll_phase"] == 1).mean(), 1),
    "n_hemohi_1": int((pd_asyn["hemohi"] == 1).sum()), "n_hemohi_0": int((pd_asyn["hemohi"] == 0).sum()),
    "n_hemohi_missing": int(pd_asyn["hemohi"].isna().sum()),
    "median_asyn_hemohi_1": pd_asyn.loc[pd_asyn["hemohi"] == 1, "asyn"].median(),
    "median_asyn_hemohi_0": pd_asyn.loc[pd_asyn["hemohi"] == 0, "asyn"].median(),
    "n_saa_available": int(pd_asyn["CSFSAA"].notna().sum()),
    "|age_LP - age_at_BL| median (y)": round((pd_asyn["age_LP"] - pd_asyn["age_at_visit"]).abs().median(), 3),
    "|age_LP - age_at_BL| >0.25y (n)": int(((pd_asyn["age_LP"] - pd_asyn["age_at_visit"]).abs() > 0.25).sum()),
}]).round(3)
save_table(asyn_dist, "eda_asyn_distribution_pd")
saa_pd = pd_bl.groupby(["CSFSAA", "CSFSAA_assay"], dropna=False).size().reset_index(name="n")
save_table(saa_pd, "eda_saa_codes_pd_baseline")

# ---------------------------------------------------------------------------
# D. PRS and ancestry
# ---------------------------------------------------------------------------
pd_bl = pd_bl.merge(prs9001[["PATNO", "Genetic_PRS_InfPop"] + [f"Genetic_PRS_PC{i}" for i in range(1, 11)]],
                    on="PATNO", how="left", validate="one_to_one")
prs_rows = [{"item": "PD with META5_proxy_PGS", "value": int(pd_bl["META5_proxy_PGS"].notna().sum())},
            {"item": "PD with GP2_proxy_PGS", "value": int(pd_bl["GP2_proxy_PGS"].notna().sum())},
            {"item": "PD with 9001 PCs", "value": int(pd_bl["Genetic_PRS_PC1"].notna().sum())},
            {"item": "Pearson r META5 vs GP2 PGS (PD)", "value": round(pd_bl[["META5_proxy_PGS", "GP2_proxy_PGS"]].corr().iloc[0, 1], 3)}]
for pop, g in pd_bl.groupby(pd_bl["Genetic_PRS_InfPop"].fillna("no 9001 data")):
    prs_rows.append({"item": f"PD InfPop={pop}: n / mean META5 PGS",
                     "value": f"{len(g)} / {g['META5_proxy_PGS'].mean():.3f}"})
for race, g in pd_bl.groupby("race"):
    prs_rows.append({"item": f"PD race code={race}: n / mean META5 PGS",
                     "value": f"{len(g)} / {g['META5_proxy_PGS'].mean():.3f}"})
with_pcs = pd_bl.dropna(subset=["Genetic_PRS_PC1", "META5_proxy_PGS"])
for i in range(1, 6):
    prs_rows.append({"item": f"r(META5 PGS, PC{i}) in PD with PCs (n={len(with_pcs)})",
                     "value": round(with_pcs["META5_proxy_PGS"].corr(with_pcs[f"Genetic_PRS_PC{i}"]), 3)})
eur = with_pcs[with_pcs["Genetic_PRS_InfPop"] == "EUR"]
prs_rows.append({"item": f"r(META5 PGS, PC1) in EUR PD (n={len(eur)})",
                 "value": round(eur["META5_proxy_PGS"].corr(eur["Genetic_PRS_PC1"]), 3)})
for flag in ["LRRK2", "GBA"]:
    carrier = pd_bl["subgroup"].astype(str).str.contains(flag)
    prs_rows.append({"item": f"PD {flag} subgroup: n / mean META5 PGS (carriers vs non)",
                     "value": f"{int(carrier.sum())} / {pd_bl.loc[carrier, 'META5_proxy_PGS'].mean():.3f} vs {pd_bl.loc[~carrier, 'META5_proxy_PGS'].mean():.3f}"})
save_table(pd.DataFrame(prs_rows), "eda_prs_ancestry_pd")

# ---------------------------------------------------------------------------
# E. Candidate baseline clinical predictors (PD, BL row only)
# ---------------------------------------------------------------------------
candidate_predictors = ["age_at_visit", "SEX", "EDUCYRS", "moca", "duration_yrs", "updrs1_score",
                        "updrs2_score", "updrs3_score", "hy", "pigd", "upsit", "upsit_pctl", "rem", "ess",
                        "gds", "stai", "scopa", "SDMTOTAL", "DVT_TOTAL_RECALL", "lns", "bjlot",
                        "PDTRTMNT", "LEDD", "APOE_e4", "BMI", "orthostasis", "race", "HISPLAT", "ASHKJEW"]
pred_rows = []
for v in candidate_predictors:
    x = pd.to_numeric(pd_bl[v], errors="coerce")
    pred_rows.append({"variable": v, "n_nonmissing": int(x.notna().sum()),
                      "pct_missing": round(100 * x.isna().mean(), 1),
                      "mean": round(x.mean(), 2), "sd": round(x.std(), 2),
                      "min": x.min(), "max": x.max(), "n_unique": x.nunique()})
save_table(pd.DataFrame(pred_rows), "eda_candidate_predictors_pd_baseline")

numeric_core = ["age_at_visit", "EDUCYRS", "moca", "duration_yrs", "updrs1_score", "updrs2_score",
                "updrs3_score", "hy", "pigd", "upsit", "rem", "ess", "gds", "scopa",
                "SDMTOTAL", "DVT_TOTAL_RECALL", "LEDD"]
corr = pd_bl[numeric_core].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
pairs = (corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
         .rename("spearman_r").reset_index().rename(columns={"level_0": "var1", "level_1": "var2"}))
pairs = pairs.reindex(pairs["spearman_r"].abs().sort_values(ascending=False).index).head(12).round(3)
save_table(pairs, "eda_predictor_top_correlations_pd")

# ---------------------------------------------------------------------------
# F/G. Attrition table (PD) and selection-bias comparison
# Primary outcome candidate used for counting: window 0-5 y, incl. BL,
# >=3 MoCA and >=2 y span (the primary outcome definition).
# ---------------------------------------------------------------------------
primary_slopes = slope_sets["window 0-5 y, incl. BL"]
eligible_outcome = set(primary_slopes.loc[(primary_slopes["n_obs"] >= 3) & (primary_slopes["span_years"] >= 2), "PATNO"])
core_clinical = ["age_at_visit", "SEX", "EDUCYRS", "moca", "duration_yrs", "updrs3_score"]
has_core = set(pd_bl.dropna(subset=core_clinical)["PATNO"])
has_asyn = set(pd_bl.loc[pd_bl["asyn"].notna(), "PATNO"])
has_pgs = set(pd_bl.loc[pd_bl["META5_proxy_PGS"].notna(), "PATNO"])
has_pcs = set(pd_bl.loc[pd_bl["Genetic_PRS_PC1"].notna(), "PATNO"])

steps = []
current = set(pd_bl["PATNO"])
steps.append(("PD (COHORT=1) with BL visit", current))
current = current & set(pd_bl.loc[pd_bl["moca"].notna(), "PATNO"]); steps.append(("+ BL MoCA", current))
for min_obs, min_span in [(2, 1), (3, 2), (4, 3)]:
    s = primary_slopes
    ids = set(s.loc[(s["n_obs"] >= min_obs) & (s["span_years"] >= min_span), "PATNO"])
    steps.append((f"+ outcome: >={min_obs} MoCA, span >={min_span} y (0-5 y window)", current & ids))
outcome_cohort = current & eligible_outcome
steps.append(("PRIMARY OUTCOME COHORT (>=3 MoCA, >=2 y)", outcome_cohort))
steps.append(("  + core clinical complete (age, sex, educ, MoCA, duration, UPDRS-III)", outcome_cohort & has_core))
steps.append(("  + CSF alpha-syn (ELISA) at BL", outcome_cohort & has_asyn))
steps.append(("  + PRS (META5 proxy PGS)", outcome_cohort & has_pgs))
steps.append(("  + alpha-syn AND PRS  [matched biomarker cohort]", outcome_cohort & has_asyn & has_pgs))
steps.append(("  + alpha-syn AND PRS AND 9001 PCs", outcome_cohort & has_asyn & has_pgs & has_pcs))
steps.append(("  + CSF Olink BL", outcome_cohort & csf_bl))
steps.append(("  + plasma Olink BL", outcome_cohort & plasma_bl))
steps.append(("  + alpha-syn AND PRS AND CSF Olink BL", outcome_cohort & has_asyn & has_pgs & csf_bl))
attrition = pd.DataFrame([{"step": name, "n_participants": len(ids)} for name, ids in steps])
save_table(attrition, "eda_attrition_pd")

# Selection bias: matched biomarker cohort vs rest of primary outcome cohort
matched = outcome_cohort & has_asyn & has_pgs
oc = pd_bl[pd_bl["PATNO"].isin(outcome_cohort)].merge(primary_slopes[["PATNO", "slope"]], on="PATNO", validate="one_to_one")
oc["in_matched"] = oc["PATNO"].isin(matched)
sel = oc.groupby("in_matched").agg(n=("PATNO", "size"), age=("age_at_visit", "mean"),
                                   pct_male=("SEX", lambda s: 100 * (s == 1).mean()), educ=("EDUCYRS", "mean"),
                                   bl_moca=("moca", "mean"), updrs3=("updrs3_score", "mean"),
                                   duration_yrs=("duration_yrs", "median"),
                                   pct_phase2=("enroll_phase", lambda s: 100 * (s == 2).mean()),
                                   pct_treated_bl=("PDTRTMNT", lambda s: 100 * (s == 1).mean()),
                                   pct_LRRK2_or_GBA=("subgroup", lambda s: 100 * s.astype(str).str.contains("LRRK2|GBA").mean()),
                                   slope_mean=("slope", "mean"), slope_sd=("slope", "std")).round(3).reset_index()
save_table(sel, "eda_selection_bias_matched_vs_rest")

# Proposed analysis cohorts: characterise them (structure only)
pcs_cohort = matched & has_pcs
gc = pd_bl.set_index("PATNO")
cohort_rows = []
for name, ids in [("primary outcome cohort", outcome_cohort), ("matched alpha-syn+PRS+PCs", pcs_cohort)]:
    g = gc.loc[sorted(ids)]
    cohort_rows.append({
        "cohort": name, "n": len(g),
        "n_EUR_InfPop": int((g["Genetic_PRS_InfPop"] == "EUR").sum()),
        "pct_APOE_e4_missing": round(100 * g["APOE_e4"].isna().mean(), 1),
        "pct_SAA_available": round(100 * g["CSFSAA"].notna().mean(), 1),
        "n_SAA_pos_LBD": int((g["CSFSAA"] == 1).sum()), "n_SAA_neg": int((g["CSFSAA"] == 0).sum()),
        "n_SAA_inconclusive_or_MSA": int(g["CSFSAA"].isin([2, 3]).sum()),
        "n_hemohi_1": int((g["hemohi"] == 1).sum()),
        "pct_updrs3_missing": round(100 * g["updrs3_score"].isna().mean(), 1),
        "n_LRRK2": int(g["subgroup"].astype(str).str.contains("LRRK2").sum()),
        "n_GBA": int(g["subgroup"].astype(str).str.contains("GBA").sum()),
        "pct_phase1": round(100 * (g["enroll_phase"] == 1).mean(), 1)})
save_table(pd.DataFrame(cohort_rows), "eda_proposed_cohorts")

# Outcome cohort slopes saved for figures only (interim, git-ignored)
primary_slopes.to_parquet(os.path.join(INTERIM, "eda_pd_slopes_window5y.parquet"), index=False)

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
for cohort, g in by_year[by_year["size"] >= 30].groupby("cohort_name"):
    ax.errorbar(g["YEAR"], g["mean"], yerr=1.96 * g["se"], marker="o", capsize=2, label=f"{cohort}")
ax.set(xlabel="Nominal visit year", ylabel="Mean MoCA (education-adjusted) ± 95% CI",
       title="A. Mean MoCA by visit year (all available)")
ax.legend(fontsize=8)

ax = axes[1]
s = primary_slopes[(primary_slopes["n_obs"] >= 3) & (primary_slopes["span_years"] >= 2)]
ax.hist(s["slope"].clip(-4, 3), bins=50, color="steelblue")
ax.axvline(0, color="k", lw=0.8)
ax.set(xlabel="Participant OLS MoCA slope, 0-5 y window (points/year)", ylabel="PD participants",
       title=f"B. Candidate primary outcome (n={len(s)})")

ax = axes[2]
for label in ["all follow-up, incl. BL", "window 0-5 y, incl. BL", "window 0-5 y, excl. BL"]:
    g = scenarios[(scenarios["scenario"] == label) & (scenarios["min_obs"] == 3)]
    ax.plot(g["min_span_years"], g["reliability"], marker="o", label=label)
ax.set(xlabel="Minimum follow-up span (years), >=3 MoCA", ylabel="Estimated slope reliability",
       title="C. Reliability of individual slopes", ylim=(0, 1))
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "eda_moca_trajectories_outcome_reliability.png"), dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ax = axes[0]
for flag, g in pd_asyn.groupby(pd_asyn["hemohi"].fillna(-1)):
    lab = {0: "Hb <200 ng/mL", 1: "Hb >=200 ng/mL", -1: "Hb missing"}[int(flag)]
    ax.hist(np.log(g["asyn"]), bins=30, alpha=0.6, label=f"{lab} (n={len(g)})")
ax.set(xlabel="log CSF alpha-synuclein (ELISA, pg/mL)", ylabel="PD participants",
       title="A. Baseline CSF alpha-syn by haemoglobin flag")
ax.legend(fontsize=8)
ax = axes[1]
for pop, g in pd_bl.groupby(pd_bl["Genetic_PRS_InfPop"].fillna("no PCs")):
    if g["META5_proxy_PGS"].notna().sum() >= 10:
        ax.hist(g["META5_proxy_PGS"].dropna(), bins=30, alpha=0.6, label=f"{pop} (n={g['META5_proxy_PGS'].notna().sum()})")
ax.set(xlabel="META5 proxy PGS", ylabel="PD participants", title="B. PRS by inferred population")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "eda_asyn_prs_distributions.png"), dpi=150)
plt.close(fig)
print("\nFigures saved.")
