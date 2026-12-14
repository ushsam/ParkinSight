"""
04_prepare_cohorts.py  — analysis-ready datasets

Builds the outcome, cohorts and baseline feature matrix.

Outcome (primary): moca_slope_5y
    OLS slope of education-adjusted MoCA (`moca`, already adjusted in the curated
    file: +1 if EDUCYRS <= 12 and score < 30 -- we do NOT adjust again) on actual
    elapsed years since the baseline visit, using records with 0 <= t <= 5.25 y.
    Eligible: baseline MoCA present, >= 3 records at >= 3 distinct times,
    span >= 2 y. Units: points/year; negative = decline.
    The window is a MAXIMUM; observed follow-up varies between 2 and 5.25 years.
Sensitivity outcomes:
    S1 moca_slope_5y_noBL: same window, baseline record excluded,
       >= 3 post-baseline records spanning >= 2 y.
    S2 eligibility flag: >= 4 records spanning >= 3 y (same slope as primary).

Cohort A: PD (COHORT = 1) with an eligible primary outcome.
Cohort B: cohort A with baseline CSF alpha-syn ELISA (> 0), META5 PGS,
          Project 9001 PC1-PC5 and the CSF haemoglobin flag.

Inputs : data/interim/raw_*.parquet (01_inventory.py), cv_outer_folds.parquet (02)
Outputs: data/processed/analysis_dataset.parquet   (participant-level, git-ignored)
         results/tables/cohort_characteristics.csv, cohort_attrition.csv,
         alpha_synuclein_inventory.csv, feature_matrix_checks.csv,
         carrier_status_check.csv
"""
import os

import numpy as np
import pandas as pd

from project_config import load_config

config = load_config()
INTERIM = config["paths"]["interim_dir"]
PROCESSED = config["paths"]["processed_dir"]
TABLES = config["paths"]["tables_dir"]
sci = config["scientific"]
WINDOW_MAX = sci["slope_window_years"] + sci["slope_window_tolerance_years"]   # 5.25 y


def save_table(df, name):
    df.to_csv(os.path.join(TABLES, f"{name}.csv"), index=False)
    print(f"\n=== {name} ===\n{df.to_string(index=False)}")


# ---------------------------------------------------------------------------
# OLS slope helper + check against synthetic examples
# ---------------------------------------------------------------------------
def ols_slope(times, scores):
    """Ordinary least-squares slope of scores on times (points per year)."""
    t = np.asarray(times, dtype=float)
    y = np.asarray(scores, dtype=float)
    t_centered = t - t.mean()
    return (t_centered * (y - y.mean())).sum() / (t_centered ** 2).sum()


# Synthetic checks: exact line, flat line, and comparison with numpy.polyfit
assert np.isclose(ols_slope([0, 1, 2, 3], [28, 27, 26, 25]), -1.0)
assert np.isclose(ols_slope([0, 2.5, 5], [26, 26, 26]), 0.0)
rng = np.random.default_rng(0)
for _ in range(100):
    t = np.sort(rng.uniform(0, 5, size=rng.integers(3, 8)))
    y = rng.integers(15, 31, size=len(t))
    assert np.isclose(ols_slope(t, y), np.polyfit(t, y, 1)[0])
print("Synthetic slope checks passed (exact lines and 100 random cases vs numpy.polyfit).")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
curated = pd.read_parquet(os.path.join(INTERIM, "raw_curated.parquet"))
consensus = pd.read_parquet(os.path.join(INTERIM, "raw_genetic_consensus.parquet"))
prs9001 = pd.read_parquet(os.path.join(INTERIM, "raw_prs_pcs_9001.parquet"))
folds = pd.read_parquet(os.path.join(INTERIM, "cv_outer_folds.parquet"))
csf_lookup = pd.read_parquet(os.path.join(INTERIM, "raw_csf_olink_lookup.parquet"))
plasma_lookup = pd.read_parquet(os.path.join(INTERIM, "raw_plasma_olink_lookup.parquet"))

baseline = curated[(curated["EVENT_ID"] == "BL") & (curated["COHORT"] == 1)].copy()
assert baseline["PATNO"].is_unique
print(f"PD participants with BL row: {len(baseline)}")

# Elapsed-time precision: age_at_visit = (visit date - birth date) / 365 in days?
days = curated["age_at_visit"] * 365
print("age_at_visit*365 within 0.01 of an integer:",
      f"{100 * (np.abs(days - days.round()) < 0.01).mean():.1f}% of rows")

# ---------------------------------------------------------------------------
# MoCA long table (PD) and slopes
# ---------------------------------------------------------------------------
moca = curated.loc[(curated["COHORT"] == 1) & curated["moca"].notna(),
                   ["PATNO", "EVENT_ID", "age_at_visit", "moca"]].copy()
bl_age = baseline.set_index("PATNO")["age_at_visit"]
moca["t"] = moca["age_at_visit"] - moca["PATNO"].map(bl_age)
assert moca["t"].notna().all() and (moca["t"] >= -0.05).all()
assert moca["moca"].between(0, 30).all()
moca["t"] = moca["t"].clip(lower=0)
in_window = moca[moca["t"] <= WINDOW_MAX]          # boundary inclusive (<= 5.25 y)
print(f"MoCA records: {len(moca)}; within 0-{WINDOW_MAX} y: {len(in_window)}; "
      f"records exactly at BL with t != 0: {int(((moca['EVENT_ID'] == 'BL') & (moca['t'] != 0)).sum())}")


def slope_table(long_df, prefix):
    rows = []
    for patno, g in long_df.groupby("PATNO"):
        n_distinct = g["t"].round(2).nunique()
        span = g["t"].max() - g["t"].min()
        slope = ols_slope(g["t"], g["moca"]) if n_distinct >= 2 else np.nan
        rows.append({"PATNO": patno, f"{prefix}_n_obs": len(g), f"{prefix}_n_distinct_times": n_distinct,
                     f"{prefix}_span_years": span, f"{prefix}": slope})
    return pd.DataFrame(rows)


primary = slope_table(in_window, "moca_slope_5y")
no_bl = slope_table(in_window[in_window["EVENT_ID"] != "BL"], "moca_slope_5y_noBL")

data = baseline.merge(primary, on="PATNO", how="left", validate="one_to_one")
data = data.merge(no_bl, on="PATNO", how="left", validate="one_to_one")

data["eligible_primary"] = (data["moca"].notna() & (data["moca_slope_5y_n_obs"] >= 3)
                            & (data["moca_slope_5y_n_distinct_times"] >= 3)
                            & (data["moca_slope_5y_span_years"] >= 2))
data["eligible_S1"] = (data["eligible_primary"] & (data["moca_slope_5y_noBL_n_obs"] >= 3)
                       & (data["moca_slope_5y_noBL_n_distinct_times"] >= 3)
                       & (data["moca_slope_5y_noBL_span_years"] >= 2))
data["eligible_S2"] = (data["eligible_primary"] & (data["moca_slope_5y_n_obs"] >= 4)
                       & (data["moca_slope_5y_span_years"] >= 3))
# Records-only rule (without the distinct-time requirement), reported for comparison
records_rule = (data["moca"].notna() & (data["moca_slope_5y_n_obs"] >= 3) & (data["moca_slope_5y_span_years"] >= 2))
print(f"Records-only rule n = {int(records_rule.sum())}; with >=3 distinct times n = {int(data['eligible_primary'].sum())}")

# ---------------------------------------------------------------------------
# Baseline features
# ---------------------------------------------------------------------------
# Carrier status: consensus genetics is the authority where available
# ('0' = no variant, other text = variant). If the participant is absent from
# the consensus file, use the enrolment subgroup only when it states carriage;
# otherwise status is UNKNOWN (NaN), never assumed non-carrier.
data = data.merge(consensus[["PATNO", "LRRK2", "GBA"]].rename(columns={"LRRK2": "cons_LRRK2", "GBA": "cons_GBA"}),
                  on="PATNO", how="left", validate="one_to_one")
carrier_rows = []
for gene in ["LRRK2", "GBA"]:
    cons = data[f"cons_{gene}"]
    from_subgroup = data["subgroup"].astype(str).str.contains(gene)
    status = pd.Series(np.nan, index=data.index)
    status[cons.notna()] = (cons[cons.notna()].astype(str) != "0").astype(float)
    status[cons.isna() & from_subgroup] = 1.0
    data[f"{gene}_carrier"] = status
    carrier_rows += [
        {"gene": gene, "item": "consensus variant", "n": int((cons.notna() & (cons.astype(str) != "0")).sum())},
        {"gene": gene, "item": "consensus no variant", "n": int((cons.astype(str) == "0").sum())},
        {"gene": gene, "item": "no consensus, subgroup carrier -> 1", "n": int((cons.isna() & from_subgroup).sum())},
        {"gene": gene, "item": "no consensus, no subgroup carrier -> unknown", "n": int((cons.isna() & ~from_subgroup).sum())},
        {"gene": gene, "item": "CONFLICT subgroup carrier but consensus '0' (consensus used)",
         "n": int((from_subgroup & (cons.astype(str) == "0")).sum())},
    ]
save_table(pd.DataFrame(carrier_rows), "carrier_status_check")

data = data.merge(prs9001[["PATNO", "Genetic_PRS_InfPop"] + [f"Genetic_PRS_PC{i}" for i in range(1, 6)]],
                  on="PATNO", how="left", validate="one_to_one")
assert (data["asyn"].dropna() > 0).all(), "Non-positive alpha-syn values cannot be log-transformed"
data["log_asyn"] = np.log(data["asyn"])

# SAA: keep categories explicit (not merged with negative).
saa_map = {0: "negative", 1: "positive_LBD", 2: "inconclusive_or_MSA", 3: "inconclusive_or_MSA"}
data["saa_status"] = data["CSFSAA"].map(saa_map).fillna("not_measured")

# Binary codes verified against the dictionary: SEX 1 = male / 0 = female,
# PDTRTMNT 1 = treated, hemohi 1 = Hb >= 200 ng/mL.
for col in ["SEX", "PDTRTMNT", "hemohi"]:
    assert set(data[col].dropna().unique()) <= {0, 1}, col

# ---------------------------------------------------------------------------
# Cohorts
# ---------------------------------------------------------------------------
pcs = [f"Genetic_PRS_PC{i}" for i in range(1, 6)]
data["in_A"] = data["eligible_primary"]
data["in_B"] = (data["in_A"] & data["log_asyn"].notna() & data["META5_proxy_PGS"].notna()
                & data[pcs].notna().all(axis=1) & data["hemohi"].notna())
data = data.merge(folds, on="PATNO", how="left", validate="one_to_one")
assert data[[f"repeat_{r}" for r in range(1, 6)]].notna().all().all()

attrition = pd.DataFrame([
    {"step": "PD with baseline visit", "n": len(data)},
    {"step": "+ baseline MoCA", "n": int(data["moca"].notna().sum())},
    {"step": "+ >=3 MoCA in 0-5.25 y, span >=2 y (records)", "n": int(records_rule.sum())},
    {"step": "+ >=3 distinct measurement times = Cohort A", "n": int(data["in_A"].sum())},
    {"step": "A + CSF alpha-syn ELISA", "n": int((data["in_A"] & data["log_asyn"].notna()).sum())},
    {"step": "A + alpha-syn + META5 PGS", "n": int((data["in_A"] & data["log_asyn"].notna() & data["META5_proxy_PGS"].notna()).sum())},
    {"step": "A + alpha-syn + PGS + PC1-5 + hemohi = Cohort B", "n": int(data["in_B"].sum())},
    {"step": "S1: A with >=3 post-BL MoCA spanning >=2 y", "n": int(data["eligible_S1"].sum())},
    {"step": "S1: B with >=3 post-BL MoCA spanning >=2 y", "n": int((data["eligible_S1"] & data["in_B"]).sum())},
    {"step": "S2: A with >=4 MoCA spanning >=3 y", "n": int(data["eligible_S2"].sum())},
    {"step": "S2: B with >=4 MoCA spanning >=3 y", "n": int((data["eligible_S2"] & data["in_B"]).sum())},
])
save_table(attrition, "cohort_attrition")

# Fold sizes after restricting to each cohort
for cohort in ["in_A", "in_B"]:
    sizes = data[data[cohort]].groupby("repeat_1").size().tolist()
    print(f"{cohort} outer-fold sizes (repeat 1): {sizes}")


def describe(df, label):
    s = df["moca_slope_5y"]
    return {"cohort": label, "n": len(df),
            "age_mean": df["age_at_visit"].mean(), "age_sd": df["age_at_visit"].std(),
            "pct_male": 100 * df["SEX"].mean(), "educ_mean": df["EDUCYRS"].mean(),
            "bl_moca_mean": df["moca"].mean(), "bl_moca_sd": df["moca"].std(),
            "updrs3_mean": df["updrs3_score"].mean(), "duration_yrs_median": df["duration_yrs"].median(),
            "pct_treated_bl": 100 * df["PDTRTMNT"].mean(),
            "pct_LRRK2_carrier_known": 100 * df["LRRK2_carrier"].mean(), "pct_LRRK2_unknown": 100 * df["LRRK2_carrier"].isna().mean(),
            "pct_GBA_carrier_known": 100 * df["GBA_carrier"].mean(), "pct_GBA_unknown": 100 * df["GBA_carrier"].isna().mean(),
            "pct_enroll_phase1": 100 * (df["enroll_phase"] == 1).mean(),
            "slope_mean": s.mean(), "slope_sd": s.std(), "slope_median": s.median(),
            "slope_p10": s.quantile(0.1), "slope_p90": s.quantile(0.9),
            "pct_slope_below_minus0.5": 100 * (s < -0.5).mean(),
            "followup_span_median": df["moca_slope_5y_span_years"].median(),
            "followup_span_p25": df["moca_slope_5y_span_years"].quantile(0.25),
            "followup_span_p75": df["moca_slope_5y_span_years"].quantile(0.75),
            "n_obs_median": df["moca_slope_5y_n_obs"].median()}


characteristics = pd.DataFrame([describe(data[data["in_A"]], "A (clinical)"),
                                describe(data[data["in_B"]], "B (matched biomarker)"),
                                describe(data[data["in_A"] & ~data["in_B"]], "A not in B")]).round(3)
save_table(characteristics, "cohort_characteristics")

# ---------------------------------------------------------------------------
# Alpha-synuclein inventory (targeted)
# ---------------------------------------------------------------------------
def olink_snca_hits(lookup):
    text = lookup.astype(str).apply(lambda col: col.str.contains("SNCA|synuclein|P37840", case=False))
    return int(text.any(axis=1).sum())


A = data[data["in_A"]]
B = data[data["in_B"]]
asyn_inventory = pd.DataFrame([
    {"measurement": "CSF alpha-syn concentration (ELISA, Project 124, 2016; pg/mL)", "variable": "asyn",
     "PD_baseline_n": int(data["asyn"].notna().sum()), "cohort_A_n": int(A["asyn"].notna().sum()),
     "with_PRS_in_A": int((A["asyn"].notna() & A["META5_proxy_PGS"].notna()).sum()),
     "QC": "hemohi flag (Hb >= 200 ng/mL) in " + str(int((A["hemohi"] == 1).sum())) + " of A; no LOD flags in curated file",
     "timing": "baseline LP (age_LP = BL age); assayed retrospectively in 2016 batch (phase-1 participants only)"},
    {"measurement": "CSF alpha-syn seed amplification (SAA; categorical)", "variable": "CSFSAA",
     "PD_baseline_n": int(data["CSFSAA"].notna().sum()), "cohort_A_n": int(A["CSFSAA"].notna().sum()),
     "with_PRS_in_A": int((A["CSFSAA"].notna() & A["META5_proxy_PGS"].notna()).sum()),
     "QC": "3 assay versions (150-h, 24-h, 35-h); in B: " + "; ".join(f"assay {k}={v}" for k, v in B["CSFSAA_assay"].value_counts().sort_index().items()),
     "timing": "baseline CSF; newest assay result per visit (retrospective)"},
    {"measurement": "CSF Olink alpha-syn (SNCA) abundance", "variable": "none",
     "PD_baseline_n": 0, "cohort_A_n": 0, "with_PRS_in_A": 0,
     "QC": f"no SNCA/alpha-synuclein/P37840 assay among {len(csf_lookup)} CSF Olink assays ({olink_snca_hits(csf_lookup)} hits)",
     "timing": "not applicable"},
    {"measurement": "Plasma Olink alpha-syn (SNCA) abundance", "variable": "none",
     "PD_baseline_n": 0, "cohort_A_n": 0, "with_PRS_in_A": 0,
     "QC": f"no SNCA/alpha-synuclein/P37840 assay among {len(plasma_lookup)} plasma Olink assays ({olink_snca_hits(plasma_lookup)} hits)",
     "timing": "not applicable"},
    {"measurement": "Other: Stage_S / NSD_Status (derived from SAA, not separate assays)", "variable": "Stage_S, NSD_Status",
     "PD_baseline_n": int(data["Stage_S"].notna().sum()), "cohort_A_n": int(A["Stage_S"].notna().sum()),
     "with_PRS_in_A": np.nan, "QC": "derived classification; not used (redundant with CSFSAA)", "timing": "visit-level"},
])
save_table(asyn_inventory, "alpha_synuclein_inventory")

# ---------------------------------------------------------------------------
# Feature-matrix checks (missingness, near-constant, collinearity) — no outcome used
# ---------------------------------------------------------------------------
clinical = sci["clinical_predictors"]
checks = []
for cohort_name, df in [("A", A), ("B", B)]:
    cols = clinical + (pcs + ["hemohi", "log_asyn", "META5_proxy_PGS", "APOE_e4"] if cohort_name == "B" else [])
    for col in cols:
        x = df[col].astype(float)
        checks.append({"cohort": cohort_name, "feature": col, "pct_missing": round(100 * x.isna().mean(), 1),
                       "n_unique": x.nunique(), "pct_most_common": round(100 * x.value_counts(normalize=True).iloc[0], 1),
                       "min": x.min(), "max": x.max()})
checks = pd.DataFrame(checks)
save_table(checks, "feature_matrix_checks")
corr_B = B[clinical + pcs + ["hemohi", "log_asyn", "META5_proxy_PGS", "APOE_e4"]].astype(float).corr(method="spearman")
upper = corr_B.where(np.triu(np.ones(corr_B.shape), 1).astype(bool)).stack()
print("\nMax |Spearman r| among cohort-B features:", round(upper.abs().max(), 3), upper.abs().idxmax())
print("Features with VIF-like concern (|r| > 0.7):", upper[upper.abs() > 0.7].round(3).to_dict())
print("SAA status in B:", B["saa_status"].value_counts().to_dict())
print("SAA status x assay in B:", B.groupby(["saa_status", "CSFSAA_assay"], dropna=False).size().to_dict())

# ---------------------------------------------------------------------------
# Save analysis dataset (participant-level -> data/processed, git-ignored)
# ---------------------------------------------------------------------------
keep = (["PATNO", "in_A", "in_B", "eligible_S1", "eligible_S2", "enroll_phase", "subgroup",
         "Genetic_PRS_InfPop", "moca_slope_5y", "moca_slope_5y_noBL", "moca_slope_5y_n_obs",
         "moca_slope_5y_span_years", "asyn", "CSFSAA", "CSFSAA_assay", "saa_status"]
        + clinical + pcs + ["hemohi", "log_asyn", "META5_proxy_PGS", "APOE_e4"]
        + [f"repeat_{r}" for r in range(1, 6)])
keep = list(dict.fromkeys(keep))
analysis = data.loc[data["in_A"], keep].reset_index(drop=True)
assert analysis["PATNO"].is_unique
analysis.to_parquet(os.path.join(PROCESSED, "analysis_dataset.parquet"), index=False)
print(f"\nSaved analysis dataset: {len(analysis)} participants (cohort B: {int(analysis['in_B'].sum())})")
