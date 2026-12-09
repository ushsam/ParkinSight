
from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

RAW_DIR = ROOT / "Datasets" / "Raw"
PROCESSED_DIR = ROOT / "Datasets" / "Processed"

PD_DIR = PROCESSED_DIR / "PD_Only"
RESULTS_DIR = PD_DIR / "Results"

OUTPUT_DIR = PROCESSED_DIR / "Longitudinal"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLINICAL_FILE = (
    RAW_DIR / "PPMI_Curated_Data_Cut_Public_20260810.xlsx"
)
CLINICAL_SHEET = "20260810"

CLUSTER_FILE = (
    RESULTS_DIR / "pd_modality_cluster_assignments_seed42.csv"
)

LONGITUDINAL_OUTPUT = OUTPUT_DIR / "longitudinal_moca.csv"
ASSIGNMENT_OUTPUT = OUTPUT_DIR / "baseline_cluster_assignments.csv"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clean_patno(series):
    """Normalize PATNO values for consistent merging."""
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.astype("Int64").astype("string")


def find_column(df, name):
    """Find a column without depending on capitalization."""
    matches = {
        str(col).strip().upper(): col
        for col in df.columns
    }

    key = name.strip().upper()

    if key not in matches:
        raise KeyError(
            f"Could not find column '{name}'. "
            f"Available columns: {list(df.columns)}"
        )

    return matches[key]


def parse_assessment_dates(series):
    """
    Parse dates from Excel values or strings.

    Handles:
    - Excel datetime values
    - MM/YYYY strings
    - General date strings
    - Excel numeric date serials
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")

        return pd.to_datetime(
            numeric,
            unit="D",
            origin="1899-12-30",
            errors="coerce"
        )

    values = series.astype("string").str.strip()

    # First try month/year format.
    parsed = pd.to_datetime(
        values,
        format="%m/%Y",
        errors="coerce"
    )

    # Then try general date parsing for remaining values.
    missing = parsed.isna()

    if missing.any():
        parsed.loc[missing] = pd.to_datetime(
            values.loc[missing],
            errors="coerce"
        )

    return parsed



# ============================================================
# 1. LOAD SELECTED CSF AND PLASMA CLUSTER ASSIGNMENTS
# ============================================================

print("\n" + "=" * 70)
print("LOADING CURRENT CSF AND PLASMA CLUSTER ASSIGNMENTS")
print("=" * 70)

clusters = pd.read_csv(CLUSTER_FILE)

required_columns = {
    "PATNO", "cluster", "modality",
    "n_components", "k", "seed"
}

missing_columns = required_columns - set(clusters.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

clusters["PATNO"] = clean_patno(clusters["PATNO"])

clusters["modality"] = (
    clusters["modality"]
    .astype(str)
    .str.strip()
    .str.upper()
)

for col in ["cluster", "n_components", "k", "seed"]:
    clusters[col] = pd.to_numeric(
        clusters[col],
        errors="coerce"
    )

clusters = clusters.dropna(
    subset=[
        "PATNO", "cluster", "modality",
        "n_components", "k", "seed"
    ]
).copy()

# ------------------------------------------------------------
# Select the final configuration for each modality.
# ------------------------------------------------------------

csf_clusters = clusters[
    (clusters["modality"] == "CSF")
    & (clusters["n_components"] == 5)
    & (clusters["k"] == 4)
    & (clusters["seed"] == 42)
].copy()

plasma_clusters = clusters[
    (clusters["modality"] == "PLASMA")
    & (clusters["n_components"] == 3)
    & (clusters["k"] == 4)
    & (clusters["seed"] == 42)
].copy()

print(f"Selected CSF assignments: {len(csf_clusters)}")
print(f"Selected plasma assignments: {len(plasma_clusters)}")

# ------------------------------------------------------------
# Validate selected assignments.
# ------------------------------------------------------------

if csf_clusters["PATNO"].duplicated().any():
    raise ValueError(
        "Duplicate PATNO values remain in selected CSF assignments."
    )

if plasma_clusters["PATNO"].duplicated().any():
    raise ValueError(
        "Duplicate PATNO values remain in selected plasma assignments."
    )

csf_ids = set(csf_clusters["PATNO"])
plasma_ids = set(plasma_clusters["PATNO"])

cohort_ids = csf_ids.union(plasma_ids)

print(f"CSF participants: {len(csf_ids)}")
print(f"Plasma participants: {len(plasma_ids)}")
print(f"Shared participants: {len(csf_ids.intersection(plasma_ids))}")
print(f"Unique participants: {len(cohort_ids)}")

if len(csf_ids) != 67:
    raise ValueError(
        f"Expected 67 CSF participants, found {len(csf_ids)}."
    )

if len(plasma_ids) != 72:
    raise ValueError(
        f"Expected 72 plasma participants, found {len(plasma_ids)}."
    )

if len(cohort_ids) != 73:
    raise ValueError(
        f"Expected 73 unique participants, found {len(cohort_ids)}."
    )

# ------------------------------------------------------------
# Combine assignments into wide format.
# ------------------------------------------------------------

csf_wide = csf_clusters[
    ["PATNO", "cluster"]
].rename(
    columns={"cluster": "CSF_cluster"}
)

plasma_wide = plasma_clusters[
    ["PATNO", "cluster"]
].rename(
    columns={"cluster": "Plasma_cluster"}
)

cluster_wide = csf_wide.merge(
    plasma_wide,
    on="PATNO",
    how="outer",
    validate="one_to_one"
)

cluster_wide = cluster_wide.sort_values(
    "PATNO"
).reset_index(drop=True)

cluster_wide.to_csv(
    ASSIGNMENT_OUTPUT,
    index=False
)

print(f"\nSaved cluster assignments: {ASSIGNMENT_OUTPUT}")


# ============================================================
# 2. LOAD PPMI CLINICAL DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING LONGITUDINAL PPMI MOCA DATA")
print("=" * 70)

clinical = pd.read_excel(
    CLINICAL_FILE,
    sheet_name=CLINICAL_SHEET
)

patno_col = find_column(clinical, "PATNO")
event_col = find_column(clinical, "EVENT_ID")
moca_col = find_column(clinical, "MOCA")
date_col = find_column(clinical, "visit_date")

# Standardize required fields.
clinical["PATNO"] = clean_patno(clinical[patno_col])

clinical["EVENT_ID"] = (
    clinical[event_col]
    .astype("string")
    .str.strip()
    .str.upper()
)

clinical["MOCA"] = pd.to_numeric(
    clinical[moca_col],
    errors="coerce"
)

clinical["assessment_date"] = parse_assessment_dates(
    clinical[date_col]
)

# Retain only the 73 participants in the current clustering cohorts.
clinical = clinical[
    clinical["PATNO"].isin(cohort_ids)
].copy()

print(f"Clinical records for selected participants: {len(clinical)}")
print(
    "Participants represented in clinical data:",
    clinical["PATNO"].nunique()
)


# ============================================================
# 3. CHECK DUPLICATE VISITS
# ============================================================

duplicate_visits = clinical.duplicated(
    subset=["PATNO", "EVENT_ID"],
    keep=False
)

if duplicate_visits.any():
    print("\nWARNING: Duplicate PATNO + EVENT_ID records found.")

    print(
        clinical.loc[
            duplicate_visits,
            ["PATNO", "EVENT_ID", "MOCA", "assessment_date"]
        ].sort_values(["PATNO", "EVENT_ID"]).to_string(index=False)
    )

    raise ValueError(
        "Resolve duplicate participant-visit records before "
        "creating the longitudinal dataset."
    )


# ============================================================
# 4. IDENTIFY EACH PARTICIPANT'S BASELINE DATE
# ============================================================

baseline = clinical[
    clinical["EVENT_ID"] == "BL"
].copy()

baseline_dates = (
    baseline.groupby("PATNO")["assessment_date"]
    .agg(
        baseline_date="first",
        number_of_dates="nunique"
    )
    .reset_index()
)

# Each participant should have exactly one valid baseline date.
invalid_baseline = baseline_dates[
    (baseline_dates["number_of_dates"] != 1)
    | (baseline_dates["baseline_date"].isna())
]

if not invalid_baseline.empty:
    raise ValueError(
        "Some participants do not have exactly one valid baseline "
        "assessment date:\n"
        f"{invalid_baseline.to_string(index=False)}"
    )

baseline_dates = baseline_dates[
    ["PATNO", "baseline_date"]
]

print(
    f"Participants with valid baseline dates: "
    f"{baseline_dates['PATNO'].nunique()}"
)


# ============================================================
# 5. CREATE LONGITUDINAL MOCA DATASET
# ============================================================

# Keep visits with a valid MoCA score and assessment date.
longitudinal = clinical.dropna(
    subset=["MOCA", "assessment_date"]
).copy()

# Attach each participant's baseline date.
longitudinal = longitudinal.merge(
    baseline_dates,
    on="PATNO",
    how="left",
    validate="many_to_one"
)

# Calculate elapsed time from baseline.
longitudinal["months_from_baseline"] = (
    (
        longitudinal["assessment_date"]
        - longitudinal["baseline_date"]
    ).dt.days / 30.4375
)

longitudinal["time_years"] = (
    longitudinal["months_from_baseline"] / 12
)

# Attach modality-specific baseline cluster assignments.
longitudinal = longitudinal.merge(
    cluster_wide,
    on="PATNO",
    how="left",
    validate="many_to_one"
)

# Sort records chronologically.
longitudinal = longitudinal.sort_values(
    ["PATNO", "assessment_date"]
).reset_index(drop=True)

# Select final columns.
longitudinal = longitudinal[
    [
        "PATNO",
        "EVENT_ID",
        "assessment_date",
        "baseline_date",
        "months_from_baseline",
        "time_years",
        "MOCA",
        "CSF_cluster",
        "Plasma_cluster"
    ]
]

# Save.
longitudinal.to_csv(
    LONGITUDINAL_OUTPUT,
    index=False
)


# ============================================================
# 6. QUALITY CHECKS AND SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("LONGITUDINAL MOCA DATASET SUMMARY")
print("=" * 70)

print(f"Unique participants: {longitudinal['PATNO'].nunique()}")
print(f"Total MoCA observations: {len(longitudinal)}")

print(
    "Participants with CSF assignments:",
    longitudinal.loc[
        longitudinal["CSF_cluster"].notna(), "PATNO"
    ].nunique()
)

print(
    "Participants with plasma assignments:",
    longitudinal.loc[
        longitudinal["Plasma_cluster"].notna(), "PATNO"
    ].nunique()
)

print(
    "Participants with both assignments:",
    longitudinal.loc[
        longitudinal["CSF_cluster"].notna()
        & longitudinal["Plasma_cluster"].notna(),
        "PATNO"
    ].nunique()
)

print("\nMoCA observations by visit:")
print(
    longitudinal.groupby("EVENT_ID")["MOCA"]
    .agg(["count", "mean", "std"])
    .sort_index()
)

print("\nObservations per participant:")
print(
    longitudinal.groupby("PATNO")
    .size()
    .describe()
)

print("\nTime range:")
print(
    f"{longitudinal['months_from_baseline'].min():.1f} to "
    f"{longitudinal['months_from_baseline'].max():.1f} months"
)

print("\nMissing values:")
print(longitudinal.isna().sum())

print("\nOutput files:")
print(f"1. {LONGITUDINAL_OUTPUT}")
print(f"2. {ASSIGNMENT_OUTPUT}")

print("\nLongitudinal dataset creation completed.")
