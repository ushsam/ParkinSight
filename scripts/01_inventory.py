"""
01_inventory.py  — data inventory and linkage

Structural inventory of the six PPMI input files. NO outcome analysis here.
  1. Reads every file / sheet once and caches it as Parquet in data/interim/
     (so later scripts do not re-parse the slow Excel files).
  2. For each table: dimensions, unique participants, observation unit
     (is PATNO or PATNO+EVENT_ID unique?), missing / duplicated keys.
  3. Participant overlap across files and visit-level overlap for biomarkers.
  4. Consistency checks between files from different releases
     (cohort labels, PRS values, genetic carrier status).

Outputs (aggregate only, no participant identifiers):
  results/tables/inventory_tables.csv
  results/tables/inventory_participant_overlap.csv
  results/tables/inventory_visit_counts.csv
  results/tables/inventory_consistency_checks.csv
  results/tables/inventory_olink_summary.csv
"""
import os

import numpy as np
import pandas as pd

from project_config import load_config

config = load_config()
RAW = config["paths"]["raw_data_dir"]
INTERIM = config["paths"]["interim_dir"]
TABLES = config["paths"]["tables_dir"]
files = config["input_files"]

# ---------------------------------------------------------------------------
# 1. Read and cache
# ---------------------------------------------------------------------------
def cache_path(name):
    return os.path.join(INTERIM, f"raw_{name}.parquet")


def read_all_tables():
    """Return a dict name -> DataFrame, reading Parquet cache if it exists."""
    names_and_sources = {
        "curated": (files["curated_data_cut"], "20260810"),
        "curated_dictionary": (files["curated_data_cut"], "Data dictionary"),
        "csf_olink": (files["csf_olink_project_9000"], "Results"),
        "csf_olink_lookup": (files["csf_olink_project_9000"], "Lookup"),
        "plasma_olink": (files["plasma_olink_project_9000"], "Results"),
        "plasma_olink_lookup": (files["plasma_olink_project_9000"], "Lookup"),
        "genetic_consensus": (files["genetic_consensus"], None),
        "prs_pcs_9001": (files["prs_pcs_project_9001"], None),
        "participant_status": (files["participant_status"], None),
    }
    tables = {}
    for name, (filename, sheet) in names_and_sources.items():
        if os.path.exists(cache_path(name)):
            tables[name] = pd.read_parquet(cache_path(name))
            continue
        path = os.path.join(RAW, filename)
        if sheet is None:
            df = pd.read_csv(path, low_memory=False)
        else:
            df = pd.read_excel(path, sheet_name=sheet)
        # Mixed-type object columns cannot always be written to Parquet;
        # convert those to string (values are unchanged, only the storage type).
        for col in df.columns:
            if df[col].dtype == object:
                types = df[col].dropna().map(type).unique()
                if len(types) > 1:
                    df[col] = df[col].astype("string")
        df.to_parquet(cache_path(name), index=False)
        tables[name] = df
    return tables


tables = read_all_tables()
print("Loaded:", {k: v.shape for k, v in tables.items()})

# ---------------------------------------------------------------------------
# 2. Per-table structure
# ---------------------------------------------------------------------------
data_tables = ["curated", "csf_olink", "plasma_olink", "genetic_consensus",
               "prs_pcs_9001", "participant_status"]
rows = []
for name in data_tables:
    df = tables[name]
    has_event = "EVENT_ID" in df.columns
    row = {
        "table": name,
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "n_unique_PATNO": df["PATNO"].nunique(),
        "n_missing_PATNO": int(df["PATNO"].isna().sum()),
        "n_duplicate_PATNO": int(df["PATNO"].duplicated().sum()),
        "n_missing_EVENT_ID": int(df["EVENT_ID"].isna().sum()) if has_event else np.nan,
        "n_duplicate_PATNO_EVENT_ID": int(df.duplicated(["PATNO", "EVENT_ID"]).sum()) if has_event else np.nan,
        "n_fully_duplicated_rows": int(df.duplicated().sum()),
        "event_ids": ";".join(sorted(df["EVENT_ID"].dropna().astype(str).unique())) if has_event else "",
    }
    if row["n_duplicate_PATNO"] == 0:
        row["observation_unit"] = "participant"
    elif has_event and row["n_duplicate_PATNO_EVENT_ID"] == 0:
        row["observation_unit"] = "participant-visit (PATNO+EVENT_ID unique)"
    else:
        row["observation_unit"] = "AMBIGUOUS: PATNO+EVENT_ID not unique"
    rows.append(row)
inventory = pd.DataFrame(rows)
inventory.to_csv(os.path.join(TABLES, "inventory_tables.csv"), index=False)
print(inventory.drop(columns="event_ids").to_string(index=False))

# Visit counts per table (number of records per EVENT_ID)
visit_counts = []
for name in ["curated", "csf_olink", "plasma_olink", "prs_pcs_9001"]:
    counts = tables[name]["EVENT_ID"].value_counts()
    for event, n in counts.items():
        visit_counts.append({"table": name, "EVENT_ID": event, "n_records": n})
pd.DataFrame(visit_counts).to_csv(os.path.join(TABLES, "inventory_visit_counts.csv"), index=False)

# ---------------------------------------------------------------------------
# 3. Participant overlap (sets of PATNO)
# ---------------------------------------------------------------------------
curated = tables["curated"]
patno_sets = {name: set(tables[name]["PATNO"].dropna().astype(int)) for name in data_tables}

# Participants with a non-missing value of key biomarkers anywhere in curated data
for var in ["moca", "asyn", "CSFSAA", "GP2_proxy_PGS", "META5_proxy_PGS"]:
    patno_sets[f"curated[{var} non-missing]"] = set(curated.loc[curated[var].notna(), "PATNO"].astype(int))
pd_patnos = set(curated.loc[curated["COHORT"] == 1, "PATNO"].astype(int))
patno_sets["curated[COHORT==1 PD]"] = pd_patnos

overlap_rows = []
for name, s in patno_sets.items():
    overlap_rows.append({
        "set": name, "n_participants": len(s),
        "in_curated": len(s & patno_sets["curated"]),
        "in_curated_PD": len(s & pd_patnos),
        "in_participant_status": len(s & patno_sets["participant_status"]),
        "in_prs_pcs_9001": len(s & patno_sets["prs_pcs_9001"]),
        "in_genetic_consensus": len(s & patno_sets["genetic_consensus"]),
        "in_csf_olink": len(s & patno_sets["csf_olink"]),
        "in_plasma_olink": len(s & patno_sets["plasma_olink"]),
    })
overlap = pd.DataFrame(overlap_rows)
overlap.to_csv(os.path.join(TABLES, "inventory_participant_overlap.csv"), index=False)
print("\nParticipant overlap:\n", overlap.to_string(index=False))

# ---------------------------------------------------------------------------
# 4. Cross-release consistency checks (each merge is validated as 1:1 or m:1)
# ---------------------------------------------------------------------------
checks = []

# 4a. Cohort at enrolment: curated (one value per participant?) vs Participant_Status
cohort_per_patno = curated.groupby("PATNO")["COHORT"].nunique()
checks.append({"check": "curated: participants with >1 COHORT value across visits",
               "value": int((cohort_per_patno > 1).sum())})
curated_cohort = curated.drop_duplicates("PATNO")[["PATNO", "COHORT"]]
status = tables["participant_status"][["PATNO", "COHORT", "ENROLL_STATUS"]]
merged = curated_cohort.merge(status, on="PATNO", how="left", validate="one_to_one",
                              suffixes=("_curated", "_status"))
checks.append({"check": "curated participants missing from Participant_Status",
               "value": int(merged["COHORT_status"].isna().sum())})
both = merged.dropna(subset=["COHORT_status"])
checks.append({"check": "COHORT disagreement curated vs Participant_Status",
               "value": int((both["COHORT_curated"].astype(int) != both["COHORT_status"].astype(int)).sum())})
for (c1, c2), n in both.groupby(["COHORT_curated", "COHORT_status"]).size().items():
    if c1 != c2:
        checks.append({"check": f"  cohort curated={c1} vs status={c2}", "value": int(n)})
for status_value, n in merged["ENROLL_STATUS"].value_counts(dropna=False).items():
    checks.append({"check": f"Participant_Status ENROLL_STATUS={status_value} (curated participants)", "value": int(n)})

# 4b. PRS: curated proxy PGS vs Project 9001 scores (curated value is per participant?)
pgs_per_patno = curated.groupby("PATNO")[["GP2_proxy_PGS", "META5_proxy_PGS"]].nunique()
checks.append({"check": "curated: participants with >1 distinct GP2/META5 PGS value",
               "value": int((pgs_per_patno > 1).any(axis=1).sum())})
curated_pgs = curated.groupby("PATNO")[["GP2_proxy_PGS", "META5_proxy_PGS"]].first().reset_index()
prs = tables["prs_pcs_9001"]
prs_cols = [c for c in prs.columns if c.startswith("Genetic_PRS_PRS")]   # numeric scores only
# Genetic_PRS_InfPop is a text label (inferred population), tabulated separately
for pop, n in prs["Genetic_PRS_InfPop"].value_counts(dropna=False).items():
    checks.append({"check": f"9001 Genetic_PRS_InfPop={pop}", "value": int(n)})
merged_prs = curated_pgs.merge(prs[["PATNO"] + prs_cols], on="PATNO", how="inner", validate="one_to_one")
for c in prs_cols:
    for pgs in ["GP2_proxy_PGS", "META5_proxy_PGS"]:
        ok = merged_prs[[c, pgs]].dropna()
        checks.append({"check": f"Pearson r {pgs} vs 9001 {c} (n={len(ok)})",
                       "value": round(ok[c].corr(ok[pgs]), 3) if len(ok) > 2 else np.nan})

# 4c. APOE: curated APOE vs genetic consensus APOE
gc = tables["genetic_consensus"]
curated_apoe = curated.groupby("PATNO")["APOE"].first().reset_index()
m_apoe = curated_apoe.merge(gc[["PATNO", "APOE"]], on="PATNO", how="inner", validate="one_to_one",
                            suffixes=("_curated", "_consensus")).dropna()
checks.append({"check": f"APOE disagreement curated vs genetic consensus (n={len(m_apoe)})",
               "value": int((m_apoe["APOE_curated"].astype(str).str.upper() != m_apoe["APOE_consensus"].astype(str).str.upper()).sum())})
# (Curated file uses lower case 'e3/e4', consensus file 'E3/E4'; compared case-insensitively.)

# 4d. Visit date format (month-year only?)
checks.append({"check": "curated visit_date example dtype", "value": str(curated["visit_date"].dtype)})
checks.append({"check": "curated rows with missing visit_date", "value": int(curated["visit_date"].isna().sum())})
checks.append({"check": "curated rows with missing age_at_visit", "value": int(curated["age_at_visit"].isna().sum())})

pd.DataFrame(checks).to_csv(os.path.join(TABLES, "inventory_consistency_checks.csv"), index=False)
print("\nConsistency checks:\n", pd.DataFrame(checks).to_string(index=False))

# ---------------------------------------------------------------------------
# 5. Olink summary
# ---------------------------------------------------------------------------
olink_rows = []
for fluid in ["csf", "plasma"]:
    df = tables[f"{fluid}_olink"]
    lookup = tables[f"{fluid}_olink_lookup"]
    npx_cols = [c for c in df.columns if c.endswith("_NPX")]
    qc_cols = [c for c in df.columns if c.endswith("_QC")]
    miss_cols = [c for c in df.columns if c.endswith("_MISS")]
    npx = df[npx_cols]
    qc_values = pd.Series(df[qc_cols].astype(str).values.ravel()).value_counts()
    olink_rows.append({
        "fluid": fluid,
        "n_samples": len(df), "n_participants": df["PATNO"].nunique(),
        "n_participants_with_BL_sample": df.loc[df["EVENT_ID"] == "BL", "PATNO"].nunique(),
        "n_assays_lookup": len(lookup), "n_unique_gene_symbols": lookup["GENE_SYMBOL"].nunique(),
        "n_npx_cols": len(npx_cols), "n_qc_cols": len(qc_cols), "n_miss_cols": len(miss_cols),
        "panels": "; ".join(f"{k}={v}" for k, v in lookup["PANEL"].value_counts().items()),
        "pct_npx_missing": round(100 * npx.isna().mean().mean(), 2),
        "qc_warning_value_counts": "; ".join(f"{k}={v}" for k, v in qc_values.head(6).items()),
        "median_assay_missingfreq": round(np.nanmedian(df[miss_cols].apply(pd.to_numeric, errors="coerce").values), 3),
        "n_assays_missingfreq_gt_0.5": int((df[miss_cols].apply(pd.to_numeric, errors="coerce").median() > 0.5).sum()),
        "n_participants_BL_in_curated_PD": len(set(df.loc[df["EVENT_ID"] == "BL", "PATNO"]) & pd_patnos),
    })
olink = pd.DataFrame(olink_rows)
olink.to_csv(os.path.join(TABLES, "inventory_olink_summary.csv"), index=False)
print("\nOlink:\n", olink.T.to_string())
