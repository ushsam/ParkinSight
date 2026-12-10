
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import kruskal, chi2_contingency
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# 1. PROJECT PATHS
# ============================================================

# Assumes this script is saved in the project root:
# /Users/jiatongli222/ParkinSight/

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "Datasets" / "Processed" / "PD_Only"

COHORT_DIR = DATA_DIR / "Cohorts"
VIEW_DIR = DATA_DIR / "Views"
RESULTS_DIR = DATA_DIR / "Results"

OUTPUT_DIR = DATA_DIR / "Characterization"
TABLE_DIR = OUTPUT_DIR / "Tables"
PLOT_DIR = OUTPUT_DIR / "Plots"

for directory in [OUTPUT_DIR, TABLE_DIR, PLOT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. INPUT FILES
# ============================================================

ASSIGNMENT_FILE = (
    RESULTS_DIR / "pd_modality_cluster_assignments_seed42.csv"
)

CSF_CLINICAL_FILE = (
    COHORT_DIR / "pd_csf_clinical_characterization.csv"
)

PLASMA_CLINICAL_FILE = (
    COHORT_DIR / "pd_plasma_clinical_characterization.csv"
)

CSF_PROTEIN_FILE = (
    VIEW_DIR / "pd_csf_zscored_proteins.csv"
)

PLASMA_PROTEIN_FILE = (
    VIEW_DIR / "pd_plasma_zscored_proteins.csv"
)


# ============================================================
# 3. SELECTED CLUSTERING CONFIGURATIONS
# ============================================================

# These must match the configurations used to generate
# pd_modality_cluster_assignments_seed42.csv.

CONFIGURATIONS = {
    "CSF": {
        "n_components": 5,
        "k": 4,
        "seed": 42,
    },
    "Plasma": {
        "n_components": 3,
        "k": 4,
        "seed": 42,
    },
}


# ============================================================
# 4. CLINICAL CHARACTERIZATION VARIABLES
# ============================================================

# These variables are used to characterize clusters after
# clustering. They are NOT used to generate cluster assignments.

CONTINUOUS_VARIABLES = [
    "age",
    "EDUCYRS",
    "duration_yrs",
    "agediag",
    "ageonset",
    "moca",
    "bjlot",
    "hvlt_immediaterecall",
    "SDMTOTAL",
    "TMT_A",
    "TMT_B",
    "updrs3_score",
    "updrs_totscore",
    "upsit",
]

CATEGORICAL_VARIABLES = [
    "SEX",
    "race",
    "HISPLAT",
    "DOMSIDE",
]

# Additional variables for descriptive summaries.
DESCRIPTIVE_VARIABLES = [
    "LEDD",
]


# ============================================================
# 5. SECONDARY BIOMARKER CHARACTERIZATION VARIABLES
# ============================================================

# These are intended for a separate secondary analysis.
# They should not be mixed into the primary clinical test family.

BIOMARKER_VARIABLES = [
    "CSFSAA",
    "abeta",
    "tau",
    "ptau",
    "asyn",
    "ptau217_plasma",
    "bd_tau_plasma",
    "IU_pTau181_CSF",
    "IU_ABeta40_CSF",
    "IU_ABeta42_CSF",
    "IU_GFAP_plasma_mean",
    "IU_NFL_plasma_mean",
    "NFL_CSF",
    "nfl_serum",
]


# ============================================================
# 6. ANALYSIS SETTINGS
# ============================================================

ID_COLUMN = "PATNO"
VISIT_COLUMN = "EVENT_ID"
BASELINE_VISIT = "BL"

FDR_METHOD = "fdr_bh"
FDR_ALPHA = 0.05

sns.set_theme(
    style="whitegrid",
    context="notebook"
)


# ============================================================
# 7. INITIALIZATION
# ============================================================

print("=" * 65)
print("PD CLUSTER CHARACTERIZATION")
print("=" * 65)

print(f"Project root: {PROJECT_ROOT}")
print(f"Output directory: {OUTPUT_DIR}")

print("\nSelected clustering configurations:")

for modality, config in CONFIGURATIONS.items():
    print(
        f"{modality}: "
        f"SparsePCA={config['n_components']}, "
        f"k={config['k']}, "
        f"seed={config['seed']}"
    )


# ============================================================
# 8. HELPER FUNCTIONS FOR LOADING AND VALIDATION
# ============================================================

def normalize_patno(data, source_name):
    """
    Standardize PATNO values so that IDs can be matched
    consistently across CSV files.

    Examples:
        3001.0 -> "3001"
        "3001 " -> "3001"
    """

    data = data.copy()

    # Handle CSVs where PATNO was saved as the index.
    if ID_COLUMN not in data.columns:

        unnamed_columns = [
            col for col in data.columns
            if str(col).startswith("Unnamed:")
        ]

        if unnamed_columns:
            first_unnamed = unnamed_columns[0]
            data = data.rename(
                columns={first_unnamed: ID_COLUMN}
            )

        else:
            raise ValueError(
                f"{source_name} does not contain "
                f"the required {ID_COLUMN} column."
            )

    data[ID_COLUMN] = (
        data[ID_COLUMN]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )

    data = data.dropna(subset=[ID_COLUMN]).copy()

    if data[ID_COLUMN].eq("").any():
        raise ValueError(
            f"{source_name} contains blank participant IDs."
        )

    return data


def check_file_exists(file_path):
    """Stop early if an expected input file is missing."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required input file not found:\n{file_path}"
        )


def check_unique_ids(data, source_name):
    """Require one row per participant."""

    duplicated = data[
        data[ID_COLUMN].duplicated(keep=False)
    ]

    if not duplicated.empty:
        duplicate_ids = (
            duplicated[ID_COLUMN]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            f"{source_name} contains duplicate participant IDs. "
            f"Examples: {duplicate_ids[:10]}. "
            "Resolve duplicates before continuing."
        )


def load_id_csv(file_path, source_name):
    """Read a CSV and standardize its participant ID column."""

    check_file_exists(file_path)

    data = pd.read_csv(file_path)

    data = normalize_patno(
        data,
        source_name
    )

    return data


# ============================================================
# 9. LOAD CLUSTER ASSIGNMENTS
# ============================================================

assignments_all = load_id_csv(
    ASSIGNMENT_FILE,
    "Cluster assignment file"
)

required_assignment_columns = [
    ID_COLUMN,
    "cluster",
    "modality",
    "n_components",
    "k",
    "seed",
]

missing_assignment_columns = [
    col for col in required_assignment_columns
    if col not in assignments_all.columns
]

if missing_assignment_columns:
    raise ValueError(
        "Cluster assignment file is missing required columns: "
        f"{missing_assignment_columns}"
    )

# Convert configuration columns to numeric values.
for column in ["cluster", "n_components", "k", "seed"]:
    assignments_all[column] = pd.to_numeric(
        assignments_all[column],
        errors="coerce"
    )

if assignments_all[
    ["cluster", "n_components", "k", "seed"]
].isna().any().any():
    raise ValueError(
        "Cluster assignments contain missing or nonnumeric "
        "cluster/configuration values."
    )

# ============================================================
# 10. FILTER TO THE SELECTED CONFIGURATIONS
# ============================================================

def select_assignments(assignments, modality, config):
    """Select assignments matching the chosen model configuration."""

    selected = assignments[
        (assignments["modality"].astype(str).str.strip() == modality)
        & (
            assignments["n_components"]
            == config["n_components"]
        )
        & (
            assignments["k"]
            == config["k"]
        )
        & (
            assignments["seed"]
            == config["seed"]
        )
    ].copy()

    if selected.empty:
        raise ValueError(
            f"No assignments found for {modality} with "
            f"n_components={config['n_components']}, "
            f"k={config['k']}, seed={config['seed']}."
        )

    selected["cluster"] = selected["cluster"].astype(int)

    observed_clusters = sorted(
        selected["cluster"].unique().tolist()
    )

    expected_clusters = list(range(config["k"]))

    if observed_clusters != expected_clusters:
        raise ValueError(
            f"{modality} has unexpected cluster labels. "
            f"Expected {expected_clusters}; "
            f"observed {observed_clusters}."
        )

    check_unique_ids(
        selected,
        f"{modality} selected assignments"
    )

    return selected[
        [
            ID_COLUMN,
            "cluster",
            "modality",
            "n_components",
            "k",
            "seed",
        ]
    ].copy()


csf_assignments = select_assignments(
    assignments_all,
    "CSF",
    CONFIGURATIONS["CSF"]
)

plasma_assignments = select_assignments(
    assignments_all,
    "Plasma",
    CONFIGURATIONS["Plasma"]
)


# ============================================================
# 11. LOAD CLINICAL CHARACTERIZATION DATA
# ============================================================

csf_clinical = load_id_csv(
    CSF_CLINICAL_FILE,
    "CSF clinical characterization file"
)

plasma_clinical = load_id_csv(
    PLASMA_CLINICAL_FILE,
    "Plasma clinical characterization file"
)


def prepare_baseline_clinical(data, source_name):
    """
    Keep baseline clinical records and require one record
    per participant.

    If EVENT_ID is absent, the input is assumed to have
    already been restricted to baseline.
    """

    data = data.copy()

    if VISIT_COLUMN in data.columns:

        data[VISIT_COLUMN] = (
            data[VISIT_COLUMN]
            .astype("string")
            .str.strip()
        )

        data = data[
            data[VISIT_COLUMN] == BASELINE_VISIT
        ].copy()

        if data.empty:
            raise ValueError(
                f"{source_name} has no records with "
                f"{VISIT_COLUMN} == '{BASELINE_VISIT}'."
            )

    check_unique_ids(
        data,
        f"{source_name} baseline data"
    )

    return data


csf_clinical = prepare_baseline_clinical(
    csf_clinical,
    "CSF clinical file"
)

plasma_clinical = prepare_baseline_clinical(
    plasma_clinical,
    "Plasma clinical file"
)


# ============================================================
# 12. MATCH ASSIGNMENTS TO CLINICAL DATA
# ============================================================

def match_clinical_data(assignments, clinical, modality):
    """
    Match cluster assignments to baseline clinical data.

    An inner join is used so that each row in the resulting
    characterization dataset has both an assignment and
    clinical information.

    Unmatched assignment IDs are saved separately.
    """

    assignment_ids = set(assignments[ID_COLUMN])
    clinical_ids = set(clinical[ID_COLUMN])

    unmatched_ids = sorted(
        assignment_ids - clinical_ids
    )

    unmatched = pd.DataFrame({
        ID_COLUMN: unmatched_ids
    })

    unmatched["modality"] = modality
    unmatched["unmatched_source"] = "clinical"

    matched = assignments.merge(
        clinical,
        on=ID_COLUMN,
        how="inner",
        validate="one_to_one",
        suffixes=("", "_clinical")
    )

    if matched.empty:
        raise ValueError(
            f"No participants matched between {modality} "
            "assignments and clinical data."
        )

    if matched[ID_COLUMN].duplicated().any():
        raise ValueError(
            f"{modality} clinical merge produced duplicate IDs."
        )

    print(
        f"\n{modality} clinical matching:"
        f"\n  Assigned participants: {len(assignments)}"
        f"\n  Clinical participants: {len(clinical)}"
        f"\n  Matched participants: {len(matched)}"
        f"\n  Unmatched assignments: {len(unmatched_ids)}"
    )

    return matched, unmatched


csf_data, csf_clinical_unmatched = match_clinical_data(
    csf_assignments,
    csf_clinical,
    "CSF"
)

plasma_data, plasma_clinical_unmatched = match_clinical_data(
    plasma_assignments,
    plasma_clinical,
    "Plasma"
)


# ============================================================
# 13. LOAD Z-SCORED PROTEIN MATRICES
# ============================================================

csf_proteins = load_id_csv(
    CSF_PROTEIN_FILE,
    "CSF z-scored protein matrix"
)

plasma_proteins = load_id_csv(
    PLASMA_PROTEIN_FILE,
    "Plasma z-scored protein matrix"
)

check_unique_ids(
    csf_proteins,
    "CSF protein matrix"
)

check_unique_ids(
    plasma_proteins,
    "Plasma protein matrix"
)


# ============================================================
# 14. MATCH ASSIGNMENTS TO PROTEIN MATRICES
# ============================================================

def match_protein_data(assignments, proteins, modality):
    """
    Join cluster assignments to the corresponding protein matrix.

    Protein columns remain unchanged. The cluster column is
    added from the assignment file.
    """

    assignment_ids = set(assignments[ID_COLUMN])
    protein_ids = set(proteins[ID_COLUMN])

    unmatched_ids = sorted(
        assignment_ids - protein_ids
    )

    unmatched = pd.DataFrame({
        ID_COLUMN: unmatched_ids
    })

    unmatched["modality"] = modality
    unmatched["unmatched_source"] = "protein_matrix"

    # Prevent accidental duplicate cluster columns.
    protein_columns = [
        col for col in proteins.columns
        if col not in [
            "cluster",
            "modality",
            "n_components",
            "k",
            "seed",
        ]
    ]

    proteins_clean = proteins[protein_columns].copy()

    matched = assignments[
        [ID_COLUMN, "cluster"]
    ].merge(
        proteins_clean,
        on=ID_COLUMN,
        how="inner",
        validate="one_to_one"
    )

    if matched.empty:
        raise ValueError(
            f"No participants matched between {modality} "
            "assignments and protein matrix."
        )

    if matched[ID_COLUMN].duplicated().any():
        raise ValueError(
            f"{modality} protein merge produced duplicate IDs."
        )

    print(
        f"\n{modality} protein matching:"
        f"\n  Assigned participants: {len(assignments)}"
        f"\n  Protein-matrix participants: {len(proteins)}"
        f"\n  Matched participants: {len(matched)}"
        f"\n  Unmatched assignments: {len(unmatched_ids)}"
    )

    return matched, unmatched


csf_protein_data, csf_protein_unmatched = match_protein_data(
    csf_assignments,
    csf_proteins,
    "CSF"
)

plasma_protein_data, plasma_protein_unmatched = match_protein_data(
    plasma_assignments,
    plasma_proteins,
    "Plasma"
)


# ============================================================
# 15. IDENTIFY SHARED PARTICIPANTS
# ============================================================

# This intersection is used only for cross-modality comparison.
# It does NOT change either modality's independent cohort.

csf_ids = set(csf_assignments[ID_COLUMN])
plasma_ids = set(plasma_assignments[ID_COLUMN])

shared_ids = sorted(
    csf_ids.intersection(plasma_ids)
)

print("\nCross-modality participant overlap:")
print(f"  CSF assigned participants: {len(csf_ids)}")
print(f"  Plasma assigned participants: {len(plasma_ids)}")
print(f"  Shared participants: {len(shared_ids)}")


# ============================================================
# 16. SAVE MATCHING AND DATA VALIDATION REPORTS
# ============================================================

unmatched_records = pd.concat(
    [
        csf_clinical_unmatched,
        plasma_clinical_unmatched,
        csf_protein_unmatched,
        plasma_protein_unmatched,
    ],
    ignore_index=True
)

unmatched_records.to_csv(
    TABLE_DIR / "unmatched_assignment_participants.csv",
    index=False
)

matching_summary = pd.DataFrame([
    {
        "modality": "CSF",
        "assigned_n": len(csf_assignments),
        "clinical_matched_n": len(csf_data),
        "protein_matched_n": len(csf_protein_data),
    },
    {
        "modality": "Plasma",
        "assigned_n": len(plasma_assignments),
        "clinical_matched_n": len(plasma_data),
        "protein_matched_n": len(plasma_protein_data),
    },
])

matching_summary.to_csv(
    TABLE_DIR / "participant_matching_summary.csv",
    index=False
)

print("\nParticipant matching summary:")
print(matching_summary.to_string(index=False))

print("\n" + "=" * 65)
print("PARTS 1–2 COMPLETED")
print("=" * 65)

print(f"CSF assignments: {len(csf_assignments)}")
print(f"Plasma assignments: {len(plasma_assignments)}")

print(f"CSF clinical data: {len(csf_data)}")
print(f"Plasma clinical data: {len(plasma_data)}")

print(f"CSF protein data: {len(csf_protein_data)}")
print(f"Plasma protein data: {len(plasma_protein_data)}")

print(f"Shared participants: {len(shared_ids)}")

print(f"\nValidation tables saved to: {TABLE_DIR}")


# ============================================================
# 17. CLUSTER SIZE SUMMARIES
# ============================================================

def summarize_cluster_sizes(assignments, modality):
    """Calculate participant counts and percentages per cluster."""

    summary = (
        assignments.groupby("cluster")
        .size()
        .reset_index(name="n")
        .sort_values("cluster")
    )

    summary["modality"] = modality

    summary["percentage"] = (
        summary["n"] / summary["n"].sum() * 100
    )

    return summary[
        ["modality", "cluster", "n", "percentage"]
    ]


csf_cluster_sizes = summarize_cluster_sizes(
    csf_assignments,
    "CSF"
)

plasma_cluster_sizes = summarize_cluster_sizes(
    plasma_assignments,
    "Plasma"
)

cluster_sizes = pd.concat(
    [csf_cluster_sizes, plasma_cluster_sizes],
    ignore_index=True
)

cluster_sizes.to_csv(
    TABLE_DIR / "cluster_sizes.csv",
    index=False
)

print("\nCluster sizes:")
print(cluster_sizes.to_string(index=False))


# ============================================================
# 18. CONTINUOUS VARIABLE DESCRIPTIVE STATISTICS
# ============================================================

def summarize_continuous_variables(data, modality, variables):
    """
    Calculate descriptive statistics within each cluster.

    Missing values are excluded separately for each variable.
    """

    available_variables = [
        var for var in variables
        if var in data.columns
    ]

    missing_variables = [
        var for var in variables
        if var not in data.columns
    ]

    if missing_variables:
        print(
            f"\n{modality}: continuous variables not found:"
        )
        print(missing_variables)

    records = []

    for cluster in sorted(data["cluster"].dropna().unique()):

        cluster_data = data[
            data["cluster"] == cluster
        ]

        for variable in available_variables:

            values = pd.to_numeric(
                cluster_data[variable],
                errors="coerce"
            ).dropna()

            if values.empty:
                continue

            records.append({
                "modality": modality,
                "cluster": cluster,
                "variable": variable,
                "n": len(values),
                "mean": values.mean(),
                "sd": values.std(),
                "median": values.median(),
                "q1": values.quantile(0.25),
                "q3": values.quantile(0.75),
                "min": values.min(),
                "max": values.max(),
            })

    return pd.DataFrame(records)


csf_continuous_summary = summarize_continuous_variables(
    csf_data,
    "CSF",
    CONTINUOUS_VARIABLES + DESCRIPTIVE_VARIABLES
)

plasma_continuous_summary = summarize_continuous_variables(
    plasma_data,
    "Plasma",
    CONTINUOUS_VARIABLES + DESCRIPTIVE_VARIABLES
)

continuous_summary = pd.concat(
    [
        csf_continuous_summary,
        plasma_continuous_summary
    ],
    ignore_index=True
)

continuous_summary.to_csv(
    TABLE_DIR / "continuous_variable_descriptive_summary.csv",
    index=False
)

print("\nContinuous-variable summary preview:")
print(continuous_summary.head(15).to_string(index=False))


# ============================================================
# 19. CATEGORICAL VARIABLE DESCRIPTIVE STATISTICS
# ============================================================

def summarize_categorical_variables(
    data,
    modality,
    variables
):
    """Calculate category counts and percentages within clusters."""

    available_variables = [
        var for var in variables
        if var in data.columns
    ]

    missing_variables = [
        var for var in variables
        if var not in data.columns
    ]

    if missing_variables:
        print(
            f"\n{modality}: categorical variables not found:"
        )
        print(missing_variables)

    records = []

    for cluster in sorted(data["cluster"].dropna().unique()):

        cluster_data = data[
            data["cluster"] == cluster
        ]

        for variable in available_variables:

            values = (
                cluster_data[variable]
                .dropna()
                .astype(str)
            )

            if values.empty:
                continue

            counts = values.value_counts()
            percentages = counts / counts.sum() * 100

            for category in counts.index:

                records.append({
                    "modality": modality,
                    "cluster": cluster,
                    "variable": variable,
                    "category": category,
                    "n": int(counts[category]),
                    "percentage": percentages[category],
                })

    return pd.DataFrame(records)


csf_categorical_summary = summarize_categorical_variables(
    csf_data,
    "CSF",
    CATEGORICAL_VARIABLES
)

plasma_categorical_summary = summarize_categorical_variables(
    plasma_data,
    "Plasma",
    CATEGORICAL_VARIABLES
)

categorical_summary = pd.concat(
    [
        csf_categorical_summary,
        plasma_categorical_summary
    ],
    ignore_index=True
)

categorical_summary.to_csv(
    TABLE_DIR / "categorical_variable_descriptive_summary.csv",
    index=False
)

print("\nCategorical-variable summary preview:")
print(categorical_summary.head(15).to_string(index=False))


# ============================================================
# 20. CLUSTER SIZE BAR PLOTS
# ============================================================

def plot_cluster_sizes(cluster_size_data, modality):

    subset = cluster_size_data[
        cluster_size_data["modality"] == modality
    ].copy()

    plt.figure(figsize=(7, 5))

    ax = sns.barplot(
        data=subset,
        x="cluster",
        y="n",
        palette="Set2",
        legend=False
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=3)

    plt.title(f"{modality} Cluster Sizes")
    plt.xlabel("Cluster")
    plt.ylabel("Number of Participants")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{modality.lower()}_cluster_sizes.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


plot_cluster_sizes(cluster_sizes, "CSF")
plot_cluster_sizes(cluster_sizes, "Plasma")


# ============================================================
# 21. CONTINUOUS VARIABLE BOXPLOTS
# ============================================================

def plot_continuous_variables(data, modality, variables):

    available_variables = [
        var for var in variables
        if var in data.columns
    ]

    for variable in available_variables:

        plot_data = data[
            ["cluster", variable]
        ].copy()

        plot_data[variable] = pd.to_numeric(
            plot_data[variable],
            errors="coerce"
        )

        plot_data = plot_data.dropna(
            subset=[variable, "cluster"]
        )

        if plot_data.empty:
            continue

        plt.figure(figsize=(7, 5))

        sns.boxplot(
            data=plot_data,
            x="cluster",
            y=variable,
            palette="Set2",
            legend=False
        )

        sns.stripplot(
            data=plot_data,
            x="cluster",
            y=variable,
            color="black",
            alpha=0.45,
            size=3
        )

        plt.title(
            f"{modality}: {variable} by Cluster"
        )

        plt.xlabel("Cluster")
        plt.ylabel(variable)
        plt.tight_layout()

        safe_variable = (
            variable.lower()
            .replace(" ", "_")
            .replace("/", "_")
        )

        plt.savefig(
            PLOT_DIR /
            f"{modality.lower()}_{safe_variable}_boxplot.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


plot_continuous_variables(
    csf_data,
    "CSF",
    CONTINUOUS_VARIABLES
)

plot_continuous_variables(
    plasma_data,
    "Plasma",
    CONTINUOUS_VARIABLES
)


# ============================================================
# 22. SAVE PARTICIPANT-LEVEL CLUSTER DATA
# ============================================================

csf_data.to_csv(
    TABLE_DIR / "csf_cluster_characterization_data.csv",
    index=False
)

plasma_data.to_csv(
    TABLE_DIR / "plasma_cluster_characterization_data.csv",
    index=False
)

print("\n" + "=" * 65)
print("PART 3 COMPLETED")
print("=" * 65)

print(f"Tables saved to: {TABLE_DIR}")
print(f"Plots saved to: {PLOT_DIR}")


# ============================================================
# 23. KRUSKAL-WALLIS TESTS FOR CONTINUOUS VARIABLES
# ============================================================

def run_kruskal_wallis(data, modality, variables):
    """
    Compare continuous variables across clusters.

    Each variable is tested independently. Missing values are
    excluded for that variable only.
    """

    records = []

    available_variables = [
        var for var in variables
        if var in data.columns
    ]

    missing_variables = [
        var for var in variables
        if var not in data.columns
    ]

    if missing_variables:
        print(
            f"\n{modality}: continuous variables not found:"
        )
        print(missing_variables)

    clusters = sorted(
        data["cluster"].dropna().unique()
    )

    for variable in available_variables:

        groups = []
        group_sizes = {}

        for cluster in clusters:

            values = pd.to_numeric(
                data.loc[
                    data["cluster"] == cluster,
                    variable
                ],
                errors="coerce"
            ).dropna()

            group_sizes[cluster] = len(values)

            if len(values) > 0:
                groups.append(values.to_numpy())

        nonempty_groups = [
            group for group in groups
            if len(group) > 0
        ]

        if len(nonempty_groups) < 2:
            continue

        # Kruskal-Wallis is not informative when all observations
        # have the same value.
        combined_values = np.concatenate(nonempty_groups)

        if np.unique(combined_values).size < 2:
            statistic = 0.0
            p_value = 1.0

        else:
            try:
                statistic, p_value = kruskal(
                    *nonempty_groups
                )
            except ValueError:
                statistic = np.nan
                p_value = np.nan

        records.append({
            "modality": modality,
            "variable": variable,
            "n_total": int(sum(group_sizes.values())),
            "cluster_n": str(group_sizes),
            "kruskal_statistic": statistic,
            "p_value": p_value,
        })

    return pd.DataFrame(records)


# ============================================================
# 24. CATEGORICAL ASSOCIATION TESTS
# ============================================================

def run_categorical_tests(data, modality, variables):
    """
    Compare categorical variables across clusters using
    chi-square tests.

    Tables with expected cell counts below 5 are flagged
    because the chi-square approximation may be unreliable.
    """

    records = []

    available_variables = [
        var for var in variables
        if var in data.columns
    ]

    missing_variables = [
        var for var in variables
        if var not in data.columns
    ]

    if missing_variables:
        print(
            f"\n{modality}: categorical variables not found:"
        )
        print(missing_variables)

    for variable in available_variables:

        subset = data[
            ["cluster", variable]
        ].dropna().copy()

        if subset.empty:
            continue

        subset[variable] = subset[variable].astype(str)

        contingency = pd.crosstab(
            subset["cluster"],
            subset[variable]
        )

        if (
            contingency.shape[0] < 2
            or contingency.shape[1] < 2
        ):
            continue

        try:
            chi2, p_value, dof, expected = chi2_contingency(
                contingency,
                correction=False
            )

            records.append({
                "modality": modality,
                "variable": variable,
                "n_total": int(contingency.to_numpy().sum()),
                "contingency_table": str(
                    contingency.to_dict()
                ),
                "test": "Chi-square",
                "statistic": chi2,
                "degrees_of_freedom": dof,
                "p_value": p_value,
                "small_expected_counts": bool(
                    (expected < 5).any()
                ),
                "minimum_expected_count": float(
                    expected.min()
                ),
            })

        except (ValueError, ZeroDivisionError) as error:
            print(
                f"Could not test {modality} {variable}: {error}"
            )

    return pd.DataFrame(records)

# ============================================================
# 25. FDR CORRECTION
# ============================================================

def apply_fdr(results, p_column="p_value"):
    """Apply Benjamini-Hochberg correction to valid p-values."""

    results = results.copy()

    if p_column not in results.columns:
        results[p_column] = pd.Series(dtype=float)

    results["fdr_p_value"] = np.nan
    results["significant_fdr"] = False

    if results.empty:
        return results

    p_values = pd.to_numeric(
        results[p_column],
        errors="coerce"
    )

    valid = (
        p_values.notna()
        & np.isfinite(p_values)
        & p_values.between(0, 1)
    )

    if valid.sum() > 0:

        reject, adjusted_p, _, _ = multipletests(
            p_values.loc[valid],
            alpha=FDR_ALPHA,
            method=FDR_METHOD
        )

        results.loc[valid, "fdr_p_value"] = adjusted_p
        results.loc[valid, "significant_fdr"] = reject

    return results

# ============================================================
# 26. RUN CLINICAL TESTS
# ============================================================

print("\n" + "=" * 65)
print("CLINICAL STATISTICAL TESTING")
print("=" * 65)

csf_continuous_tests = run_kruskal_wallis(
    csf_data,
    "CSF",
    CONTINUOUS_VARIABLES
)

plasma_continuous_tests = run_kruskal_wallis(
    plasma_data,
    "Plasma",
    CONTINUOUS_VARIABLES
)

csf_categorical_tests = run_categorical_tests(
    csf_data,
    "CSF",
    CATEGORICAL_VARIABLES
)

plasma_categorical_tests = run_categorical_tests(
    plasma_data,
    "Plasma",
    CATEGORICAL_VARIABLES
)


# Apply FDR separately within each modality and test family.
csf_continuous_tests = apply_fdr(csf_continuous_tests)
plasma_continuous_tests = apply_fdr(plasma_continuous_tests)

csf_categorical_tests = apply_fdr(csf_categorical_tests)
plasma_categorical_tests = apply_fdr(plasma_categorical_tests)


# ============================================================
# 27. SAVE CLINICAL TEST RESULTS
# ============================================================

clinical_continuous_results = pd.concat(
    [
        csf_continuous_tests,
        plasma_continuous_tests
    ],
    ignore_index=True
)

clinical_categorical_results = pd.concat(
    [
        csf_categorical_tests,
        plasma_categorical_tests
    ],
    ignore_index=True
)

clinical_continuous_results.to_csv(
    TABLE_DIR / "clinical_continuous_tests.csv",
    index=False
)

clinical_categorical_results.to_csv(
    TABLE_DIR / "clinical_categorical_tests.csv",
    index=False
)


# Combined table for convenience.
clinical_test_results = pd.concat(
    [
        clinical_continuous_results.assign(
            test_family="continuous"
        ),
        clinical_categorical_results.assign(
            test_family="categorical"
        )
    ],
    ignore_index=True,
    sort=False
)

clinical_test_results.to_csv(
    TABLE_DIR / "clinical_all_test_results.csv",
    index=False
)


# ============================================================
# 28. PRINT SIGNIFICANT CLINICAL RESULTS
# ============================================================

print("\nFDR-significant continuous clinical variables:")

significant_continuous = clinical_continuous_results[
    clinical_continuous_results["significant_fdr"]
]

if significant_continuous.empty:
    print("None.")
else:
    print(
        significant_continuous[
            [
                "modality",
                "variable",
                "p_value",
                "fdr_p_value"
            ]
        ].to_string(index=False)
    )


print("\nFDR-significant categorical clinical variables:")

significant_categorical = clinical_categorical_results[
    clinical_categorical_results["significant_fdr"]
]

if significant_categorical.empty:
    print("None.")
else:
    print(
        significant_categorical[
            [
                "modality",
                "variable",
                "test",
                "p_value",
                "fdr_p_value",
                "small_expected_counts"
            ]
        ].to_string(index=False)
    )


print("\n" + "=" * 65)
print("PART 4 COMPLETED")
print("=" * 65)


# ============================================================
# 29. PROTEIN-LEVEL KRUSKAL-WALLIS TESTS
# ============================================================

def run_protein_tests(protein_data, modality):
    """
    Test each protein for differences across clusters.

    Protein values are expected to be z-scored.
    PATNO and cluster are excluded from the feature list.
    FDR is applied across all tested proteins within modality.
    """

    excluded_columns = {
        ID_COLUMN,
        "cluster",
        "modality",
        "n_components",
        "k",
        "seed",
    }

    protein_columns = [
        col for col in protein_data.columns
        if col not in excluded_columns
    ]

    records = []

    clusters = sorted(
        protein_data["cluster"].dropna().unique()
    )

    for protein in protein_columns:

        groups = []
        group_sizes = {}

        for cluster in clusters:

            values = pd.to_numeric(
                protein_data.loc[
                    protein_data["cluster"] == cluster,
                    protein
                ],
                errors="coerce"
            ).dropna()

            group_sizes[cluster] = len(values)

            if not values.empty:
                groups.append(values.to_numpy())

        if len(groups) < 2:
            continue

        combined_values = np.concatenate(groups)

        if np.unique(combined_values).size < 2:
            statistic = 0.0
            p_value = 1.0

        else:
            try:
                statistic, p_value = kruskal(*groups)

            except ValueError:
                statistic = np.nan
                p_value = np.nan

        records.append({
            "modality": modality,
            "protein": protein,
            "n_total": int(sum(group_sizes.values())),
            "cluster_n": str(group_sizes),
            "kruskal_statistic": statistic,
            "p_value": p_value,
        })

    results = pd.DataFrame(records)

    if results.empty:
        print(f"{modality}: no proteins could be tested.")
        return results

    results = apply_fdr(results)

    results = results.sort_values(
        ["p_value", "protein"],
        na_position="last"
    ).reset_index(drop=True)

    return results


# ============================================================
# 30. RUN PROTEIN TESTS FOR EACH MODALITY
# ============================================================

print("\n" + "=" * 65)
print("PROTEIN-LEVEL CHARACTERIZATION")
print("=" * 65)

csf_protein_tests = run_protein_tests(
    csf_protein_data,
    "CSF"
)

plasma_protein_tests = run_protein_tests(
    plasma_protein_data,
    "Plasma"
)


# ============================================================
# 31. SAVE PROTEIN TEST RESULTS
# ============================================================

csf_protein_tests.to_csv(
    TABLE_DIR / "csf_protein_cluster_tests.csv",
    index=False
)

plasma_protein_tests.to_csv(
    TABLE_DIR / "plasma_protein_cluster_tests.csv",
    index=False
)

protein_test_results = pd.concat(
    [
        csf_protein_tests,
        plasma_protein_tests
    ],
    ignore_index=True
)

protein_test_results.to_csv(
    TABLE_DIR / "all_protein_cluster_tests.csv",
    index=False
)


# ============================================================
# 32. EXPORT FDR-SIGNIFICANT PROTEINS
# ============================================================

csf_significant_proteins = (
    csf_protein_tests[
        csf_protein_tests["significant_fdr"]
    ].copy()
    if not csf_protein_tests.empty
    else pd.DataFrame()
)

plasma_significant_proteins = (
    plasma_protein_tests[
        plasma_protein_tests["significant_fdr"]
    ].copy()
    if not plasma_protein_tests.empty
    else pd.DataFrame()
)

csf_significant_proteins.to_csv(
    TABLE_DIR / "csf_fdr_significant_proteins.csv",
    index=False
)

plasma_significant_proteins.to_csv(
    TABLE_DIR / "plasma_fdr_significant_proteins.csv",
    index=False
)


# ============================================================
# 33. CALCULATE CLUSTER MEAN PROTEIN PROFILES
# ============================================================

def calculate_cluster_protein_means(protein_data, modality):

    excluded_columns = {
        ID_COLUMN,
        "cluster",
        "modality",
        "n_components",
        "k",
        "seed",
    }

    protein_columns = [
        col for col in protein_data.columns
        if col not in excluded_columns
    ]

    numeric_data = protein_data[
        ["cluster"] + protein_columns
    ].copy()

    for protein in protein_columns:
        numeric_data[protein] = pd.to_numeric(
            numeric_data[protein],
            errors="coerce"
        )

    means = (
        numeric_data
        .groupby("cluster")[protein_columns]
        .mean()
    )

    means.index.name = "cluster"

    means.to_csv(
        TABLE_DIR /
        f"{modality.lower()}_cluster_mean_protein_profiles.csv"
    )

    return means


csf_protein_means = calculate_cluster_protein_means(
    csf_protein_data,
    "CSF"
)

plasma_protein_means = calculate_cluster_protein_means(
    plasma_protein_data,
    "Plasma"
)


# ============================================================
# 34. PLOT PROTEIN HEATMAPS
# ============================================================

def plot_protein_heatmap(
    protein_means,
    protein_tests,
    modality,
    top_n=25
):
    """
    Plot cluster mean z-scores for selected proteins.

    If FDR-significant proteins exist, plot those.
    Otherwise, plot the top nominal proteins and label the
    heatmap as exploratory.
    """

    if protein_means.empty or protein_tests.empty:
        print(
            f"{modality}: heatmap skipped because "
            "protein results are empty."
        )
        return

    significant = protein_tests[
        protein_tests["significant_fdr"]
    ]

    if not significant.empty:

        selected_proteins = (
            significant
            .sort_values("fdr_p_value")
            ["protein"]
            .head(top_n)
            .tolist()
        )

        plot_title = (
            f"{modality}: FDR-Significant Protein Profiles"
        )

        filename = (
            f"{modality.lower()}_significant_protein_heatmap.png"
        )

    else:

        selected_proteins = (
            protein_tests
            .sort_values("p_value")
            ["protein"]
            .head(top_n)
            .tolist()
        )

        plot_title = (
            f"{modality}: Top Nominal Protein Signals "
            "(Exploratory; Not FDR-Significant)"
        )

        filename = (
            f"{modality.lower()}_exploratory_protein_heatmap.png"
        )

    selected_proteins = [
        protein for protein in selected_proteins
        if protein in protein_means.columns
    ]

    if not selected_proteins:
        return

    heatmap_data = protein_means[
        selected_proteins
    ].T

    plt.figure(
        figsize=(
            max(8, len(protein_means.index) * 1.5),
            max(7, len(selected_proteins) * 0.35)
        )
    )

    sns.heatmap(
        heatmap_data,
        cmap="vlag",
        center=0,
        linewidths=0.2,
        cbar_kws={
            "label": "Mean protein z-score"
        }
    )

    plt.title(plot_title)
    plt.xlabel("Cluster")
    plt.ylabel("Protein")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


plot_protein_heatmap(
    csf_protein_means,
    csf_protein_tests,
    "CSF"
)

plot_protein_heatmap(
    plasma_protein_means,
    plasma_protein_tests,
    "Plasma"
)


# ============================================================
# 35. PLOT TOP NOMINAL PROTEINS
# ============================================================

def plot_top_nominal_proteins(
    protein_means,
    protein_tests,
    modality,
    top_n=10
):
    """Plot cluster means for the top nominal protein signals."""

    if protein_tests.empty:
        return

    top_proteins = (
        protein_tests
        .dropna(subset=["p_value"])
        .sort_values("p_value")
        ["protein"]
        .head(top_n)
        .tolist()
    )

    top_proteins = [
        protein for protein in top_proteins
        if protein in protein_means.columns
    ]

    if not top_proteins:
        return

    plot_data = protein_means[
        top_proteins
    ].T

    plt.figure(figsize=(10, max(5, len(top_proteins) * 0.45)))

    sns.heatmap(
        plot_data,
        cmap="vlag",
        center=0,
        annot=False,
        cbar_kws={
            "label": "Mean protein z-score"
        }
    )

    plt.title(
        f"{modality}: Top {len(top_proteins)} Nominal Proteins "
        "(Exploratory)"
    )

    plt.xlabel("Cluster")
    plt.ylabel("Protein")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR /
        f"{modality.lower()}_top_nominal_proteins.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


plot_top_nominal_proteins(
    csf_protein_means,
    csf_protein_tests,
    "CSF"
)

plot_top_nominal_proteins(
    plasma_protein_means,
    plasma_protein_tests,
    "Plasma"
)


# ============================================================
# 36. PRINT PROTEIN TEST SUMMARY
# ============================================================

print("\nProtein testing summary:")

for modality, results in [
    ("CSF", csf_protein_tests),
    ("Plasma", plasma_protein_tests),
]:

    if results.empty:
        print(f"{modality}: no proteins tested.")
        continue

    n_tested = len(results)
    n_significant = int(
        results["significant_fdr"].sum()
    )

    print(
        f"{modality}: "
        f"{n_tested} proteins tested; "
        f"{n_significant} FDR-significant."
    )

    print(f"Top nominal results for {modality}:")

    print(
        results[
            [
                "protein",
                "p_value",
                "fdr_p_value",
                "significant_fdr"
            ]
        ].head(10).to_string(index=False)
    )


print("\n" + "=" * 65)
print("PART 5 COMPLETED")
print("=" * 65)


# ============================================================
# 37. SECONDARY BIOMARKER CHARACTERIZATION
# ============================================================

# CSFSAA is treated as a categorical biomarker/status variable.
# The remaining listed biomarkers are treated as continuous
# when they are present and can be converted to numeric values.

CSFSAA_CATEGORICAL = ["CSFSAA"]

CONTINUOUS_BIOMARKERS = [
    variable for variable in BIOMARKER_VARIABLES
    if variable not in CSFSAA_CATEGORICAL
]


# ============================================================
# 38. RUN SECONDARY BIOMARKER TESTS
# ============================================================

def run_biomarker_analysis(data, modality):
    """
    Run a separate biomarker analysis.

    Continuous biomarkers:
        Kruskal-Wallis tests.

    Categorical biomarkers:
        Chi-square tests, with warnings for sparse expected counts.

    FDR correction is performed separately for continuous
    and categorical biomarker families within each modality.
    """

    available_continuous = [
        variable for variable in CONTINUOUS_BIOMARKERS
        if variable in data.columns
    ]

    available_categorical = [
        variable for variable in CSFSAA_CATEGORICAL
        if variable in data.columns
    ]

    missing_biomarkers = [
        variable for variable in BIOMARKER_VARIABLES
        if variable not in data.columns
    ]

    if missing_biomarkers:
        print(
            f"\n{modality}: biomarkers not found in clinical data:"
        )
        print(missing_biomarkers)

    continuous_results = run_kruskal_wallis(
        data,
        modality,
        available_continuous
    )

    categorical_results = run_categorical_tests(
        data,
        modality,
        available_categorical
    )

    continuous_results = apply_fdr(
        continuous_results
    )

    categorical_results = apply_fdr(
        categorical_results
    )

    return continuous_results, categorical_results


csf_biomarker_continuous, csf_biomarker_categorical = (
    run_biomarker_analysis(
        csf_data,
        "CSF"
    )
)

plasma_biomarker_continuous, plasma_biomarker_categorical = (
    run_biomarker_analysis(
        plasma_data,
        "Plasma"
    )
)


# ============================================================
# 39. SAVE BIOMARKER RESULTS
# ============================================================

biomarker_continuous_results = pd.concat(
    [
        csf_biomarker_continuous,
        plasma_biomarker_continuous
    ],
    ignore_index=True
)

biomarker_categorical_results = pd.concat(
    [
        csf_biomarker_categorical,
        plasma_biomarker_categorical
    ],
    ignore_index=True
)

biomarker_continuous_results.to_csv(
    TABLE_DIR / "biomarker_continuous_tests.csv",
    index=False
)

biomarker_categorical_results.to_csv(
    TABLE_DIR / "biomarker_categorical_tests.csv",
    index=False
)


# ============================================================
# 40. CROSS-MODALITY CLUSTER CORRESPONDENCE
# ============================================================

# Only participants assigned in BOTH modalities are included.
# This does not alter the independent CSF and plasma cohorts.

csf_shared = csf_assignments[
    csf_assignments[ID_COLUMN].isin(shared_ids)
][
    [ID_COLUMN, "cluster"]
].rename(
    columns={"cluster": "csf_cluster"}
)

plasma_shared = plasma_assignments[
    plasma_assignments[ID_COLUMN].isin(shared_ids)
][
    [ID_COLUMN, "cluster"]
].rename(
    columns={"cluster": "plasma_cluster"}
)

cross_modality = csf_shared.merge(
    plasma_shared,
    on=ID_COLUMN,
    how="inner",
    validate="one_to_one"
)

if cross_modality.empty:
    raise ValueError(
        "No shared participants available for "
        "cross-modality comparison."
    )

if len(cross_modality) != len(shared_ids):
    print(
        "Warning: the number of participants in the "
        "cross-modality merge differs from shared_ids."
    )

cross_modality.to_csv(
    TABLE_DIR / "cross_modality_shared_participant_assignments.csv",
    index=False
)


# ============================================================
# 41. CALCULATE ADJUSTED RAND INDEX
# ============================================================

cross_modality_ari = adjusted_rand_score(
    cross_modality["csf_cluster"],
    cross_modality["plasma_cluster"]
)

ari_summary = pd.DataFrame([{
    "n_shared_participants": len(cross_modality),
    "csf_k": CONFIGURATIONS["CSF"]["k"],
    "plasma_k": CONFIGURATIONS["Plasma"]["k"],
    "adjusted_rand_index": cross_modality_ari,
}])

ari_summary.to_csv(
    TABLE_DIR / "cross_modality_ari.csv",
    index=False
)

print("\nCross-modality comparison:")
print(f"Shared participants: {len(cross_modality)}")
print(f"Adjusted Rand Index: {cross_modality_ari:.4f}")


# ============================================================
# 42. CROSS-MODALITY CLUSTER CONTINGENCY TABLE
# ============================================================

cross_tab = pd.crosstab(
    cross_modality["csf_cluster"],
    cross_modality["plasma_cluster"],
    rownames=["CSF cluster"],
    colnames=["Plasma cluster"]
)

cross_tab.to_csv(
    TABLE_DIR / "cross_modality_cluster_crosstab.csv"
)

# Row-normalized table: within each CSF cluster, show the
# distribution of participants across plasma clusters.

cross_tab_normalized = cross_tab.div(
    cross_tab.sum(axis=1),
    axis=0
)

cross_tab_normalized.to_csv(
    TABLE_DIR / "cross_modality_cluster_crosstab_row_normalized.csv"
)


# ============================================================
# 43. PLOT CROSS-MODALITY CLUSTER CORRESPONDENCE
# ============================================================

plt.figure(figsize=(7, 6))

sns.heatmap(
    cross_tab_normalized,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    vmin=0,
    vmax=1,
    cbar_kws={
        "label": "Proportion within CSF cluster"
    }
)

plt.title(
    f"CSF–Plasma Cluster Correspondence\n"
    f"Shared participants: {len(cross_modality)} | "
    f"ARI: {cross_modality_ari:.3f}"
)

plt.xlabel("Plasma cluster")
plt.ylabel("CSF cluster")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "cross_modality_cluster_correspondence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 44. CREATE FINAL ANALYSIS SUMMARY
# ============================================================

def count_significant(results):
    """Count FDR-significant results safely."""

    if results.empty or "significant_fdr" not in results.columns:
        return 0

    return int(results["significant_fdr"].fillna(False).sum())


summary_records = []

for modality, assignments, clinical, protein_results in [
    (
        "CSF",
        csf_assignments,
        csf_data,
        csf_protein_tests
    ),
    (
        "Plasma",
        plasma_assignments,
        plasma_data,
        plasma_protein_tests
    ),
]:

    if modality == "CSF":
        continuous_results = csf_continuous_tests
        categorical_results = csf_categorical_tests
        biomarker_continuous = csf_biomarker_continuous
        biomarker_categorical = csf_biomarker_categorical

    else:
        continuous_results = plasma_continuous_tests
        categorical_results = plasma_categorical_tests
        biomarker_continuous = plasma_biomarker_continuous
        biomarker_categorical = plasma_biomarker_categorical

    summary_records.append({
        "modality": modality,
        "assigned_n": len(assignments),
        "clinical_matched_n": len(clinical),
        "cluster_count": clinical["cluster"].nunique(),
        "n_continuous_clinical_tests": len(continuous_results),
        "n_significant_continuous_clinical": count_significant(
            continuous_results
        ),
        "n_categorical_clinical_tests": len(categorical_results),
        "n_significant_categorical_clinical": count_significant(
            categorical_results
        ),
        "n_proteins_tested": len(protein_results),
        "n_fdr_significant_proteins": count_significant(
            protein_results
        ),
        "n_continuous_biomarker_tests": len(
            biomarker_continuous
        ),
        "n_significant_continuous_biomarkers": count_significant(
            biomarker_continuous
        ),
        "n_categorical_biomarker_tests": len(
            biomarker_categorical
        ),
        "n_significant_categorical_biomarkers": count_significant(
            biomarker_categorical
        ),
    })


final_summary = pd.DataFrame(summary_records)

final_summary.to_csv(
    TABLE_DIR / "final_characterization_summary.csv",
    index=False
)

print("\nFinal characterization summary:")
print(final_summary.to_string(index=False))


# ============================================================
# 45. WRITE FINAL TEXT REPORT
# ============================================================

report_lines = []

report_lines.append("=" * 70)
report_lines.append("PD PROTEOMICS CLUSTER CHARACTERIZATION REPORT")
report_lines.append("=" * 70)

report_lines.append("")
report_lines.append("CLUSTERING CONFIGURATIONS")
report_lines.append("")

for modality, config in CONFIGURATIONS.items():
    report_lines.append(
        f"{modality}: "
        f"SparsePCA={config['n_components']}, "
        f"k={config['k']}, "
        f"seed={config['seed']}"
    )

report_lines.append("")
report_lines.append("PARTICIPANT COUNTS")
report_lines.append("")

for _, row in matching_summary.iterrows():
    report_lines.append(
        f"{row['modality']}: "
        f"{row['assigned_n']} assigned; "
        f"{row['clinical_matched_n']} matched to clinical data; "
        f"{row['protein_matched_n']} matched to protein data."
    )

report_lines.append(
    f"Shared CSF–plasma participants: {len(cross_modality)}"
)

report_lines.append("")
report_lines.append("CLUSTER SIZES")
report_lines.append("")

for modality in ["CSF", "Plasma"]:

    subset = cluster_sizes[
        cluster_sizes["modality"] == modality
    ]

    report_lines.append(f"{modality}:")

    for _, row in subset.iterrows():
        report_lines.append(
            f"  Cluster {int(row['cluster'])}: "
            f"n={int(row['n'])} "
            f"({row['percentage']:.1f}%)"
        )

report_lines.append("")
report_lines.append("CLINICAL CHARACTERIZATION")
report_lines.append("")

for modality, continuous_results, categorical_results in [
    (
        "CSF",
        csf_continuous_tests,
        csf_categorical_tests
    ),
    (
        "Plasma",
        plasma_continuous_tests,
        plasma_categorical_tests
    ),
]:

    report_lines.append(f"{modality}:")

    report_lines.append(
        "  FDR-significant continuous clinical variables: "
        f"{count_significant(continuous_results)}"
    )

    report_lines.append(
        "  FDR-significant categorical clinical variables: "
        f"{count_significant(categorical_results)}"
    )

report_lines.append("")
report_lines.append("PROTEIN CHARACTERIZATION")
report_lines.append("")

for modality, results in [
    ("CSF", csf_protein_tests),
    ("Plasma", plasma_protein_tests)
]:

    report_lines.append(
        f"{modality}: "
        f"{len(results)} proteins tested; "
        f"{count_significant(results)} FDR-significant."
    )

report_lines.append("")
report_lines.append("SECONDARY BIOMARKER CHARACTERIZATION")
report_lines.append("")

for modality, continuous_results, categorical_results in [
    (
        "CSF",
        csf_biomarker_continuous,
        csf_biomarker_categorical
    ),
    (
        "Plasma",
        plasma_biomarker_continuous,
        plasma_biomarker_categorical
    ),
]:

    report_lines.append(
        f"{modality}: "
        f"{count_significant(continuous_results)} "
        "FDR-significant continuous biomarkers; "
        f"{count_significant(categorical_results)} "
        "FDR-significant categorical biomarkers."
    )

report_lines.append("")
report_lines.append("CROSS-MODALITY COMPARISON")
report_lines.append("")

report_lines.append(
    f"Shared participants: {len(cross_modality)}"
)

report_lines.append(
    f"Adjusted Rand Index: {cross_modality_ari:.4f}"
)

report_lines.append("")
report_lines.append("INTERPRETATION AND LIMITATIONS")
report_lines.append("")

report_lines.append(
    "CSF and plasma clustering were performed independently. "
    "The shared-participant subset was used only for the "
    "cross-modality comparison."
)

report_lines.append(
    "The selected four-cluster solutions should be interpreted "
    "as exploratory groupings rather than established biological "
    "Parkinson's disease subtypes."
)

report_lines.append(
    "High silhouette values and repeatability across random "
    "initialization seeds do not establish robustness to "
    "participant sampling."
)

report_lines.append(
    "In the separate participant-resampling analysis, the "
    "mean ARI against the original assignments was approximately "
    "0.016 for CSF and 0.016 for plasma. This indicates low "
    "participant-resampling stability and should be considered "
    "when interpreting the cluster results."
)

report_lines.append(
    "The absence of FDR-significant individual proteins does "
    "not rule out multivariate structure, but it means that "
    "the current analysis does not identify strong individual "
    "protein-level differences after multiple-testing correction."
)

report_lines.append(
    "Clinical and biomarker comparisons are post-clustering "
    "characterization analyses. They do not independently "
    "validate the clusters, and results should be interpreted "
    "cautiously given the modest cohort sizes and multiple "
    "comparisons."
)

report_lines.append("")
report_lines.append("OUTPUTS")
report_lines.append("")

report_lines.append(f"Tables: {TABLE_DIR}")
report_lines.append(f"Plots: {PLOT_DIR}")

report_lines.append("")
report_lines.append("=" * 70)
report_lines.append("END OF REPORT")
report_lines.append("=" * 70)

report_text = "\n".join(report_lines)

with open(
    OUTPUT_DIR / "pd_cluster_characterization_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report_text)

print("\n")
print(report_text)


# ============================================================
# 46. FINAL COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("PD CLUSTER CHARACTERIZATION COMPLETED")
print("=" * 70)

print(f"Output directory: {OUTPUT_DIR}")
print(f"Tables: {TABLE_DIR}")
print(f"Plots: {PLOT_DIR}")
print(
    "Report: "
    f"{OUTPUT_DIR / 'pd_cluster_characterization_report.txt'}"
)
