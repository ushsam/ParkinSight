"""
09_pd_only_clustering.py

PD-only, modality-specific baseline proteomics clustering.

Design:
1. Identify baseline participants with a diagnosed PD subgroup from the
   curated PPMI clinical workbook.
2. Load Project 9000 baseline CSF and plasma data independently.
3. Create separate PD-CSF and PD-plasma cohorts (no three-way intersection).
4. For each modality independently:
   - retain proteins with <= 5% missing values;
   - KNN-impute remaining missing values;
   - remove zero-variance proteins;
   - z-score proteins across participants;
   - fit SparsePCA;
   - cluster SparsePCA scores with K-means (k=2..5);
   - assess silhouette and stability across random seeds;
   - generate a t-SNE visualization.
5. Export clinical/subgroup information separately for downstream
   characterization. Clinical variables are NOT clustering inputs.

Run from the ParkinSight project root:
    python 09_pd_only_clustering.py

Check the CONFIGURATION section if your workbook locations or sheet names
differ. This script intentionally fails on ambiguous duplicate baseline
records rather than silently choosing one.
"""

from pathlib import Path
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import SparsePCA
from sklearn.impute import KNNImputer
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "Datasets" / "Raw"
OUTPUT_DIR = ROOT / "Datasets" / "Processed" / "PD_Only"
COHORT_DIR = OUTPUT_DIR / "Cohorts"
VIEW_DIR = OUTPUT_DIR / "Views"
SPCA_DIR = OUTPUT_DIR / "SparsePCA"
RESULT_DIR = OUTPUT_DIR / "Results"
PLOT_DIR = OUTPUT_DIR / "Plots"

for folder in [OUTPUT_DIR, COHORT_DIR, VIEW_DIR, SPCA_DIR, RESULT_DIR, PLOT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

CLINICAL_FILE = RAW_DIR / "PPMI_Curated_Data_Cut_Public_20260810.xlsx"
CSF_FILE = RAW_DIR / "ppmi_project_9000_csf.xlsx"
PLASMA_FILE = RAW_DIR / "ppmi_project_9000_plasma.xlsx"

CLINICAL_SHEET = "20260810"
CSF_SHEET = "Results"
PLASMA_SHEET = "Results"

# Confirmed PPMI subgroup labels representing diagnosed PD.
PD_SUBGROUPS = {
    "Sporadic PD",
    "LRRK2 PD",
    "GBA PD",
    "PRKN PD",
    "SNCA PD",
    "LRRK2 and GBA PD",
}

BASELINE_EVENT = "BL"

# Proteomics preprocessing
MAX_MISSINGNESS = 0.05       # remove proteins with >5% missingness
KNN_NEIGHBORS = 5
KNN_WEIGHTS = "distance"

# SparsePCA sensitivity settings.
# Alpha is a tuning parameter; the cited method excerpt does not specify it.
SPCA_COMPONENTS = [3, 5, 10]
SPCA_ALPHA = 1.0
SPCA_RIDGE_ALPHA = 0.01
SPCA_MAX_ITER = 1000
SPCA_TOL = 1e-8

# K-means clustering
K_VALUES = [2, 3, 4, 5]
RANDOM_SEEDS = list(range(42, 72))  # 30 initializations
KMEANS_N_INIT = 20

# t-SNE is visualization only, not a clustering or validation method.
TSNE_RANDOM_STATE = 42


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def clean_patno(values):
    """Convert participant IDs to consistent integer-like strings."""
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.round().astype("Int64").astype("string")


def find_column(df, candidates, required=True):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    if required:
        raise ValueError(
            f"Could not find any of {candidates}. "
            f"Available columns: {list(df.columns)}"
        )
    return None


def read_excel_checked(path, sheet_name):
    if not path.exists():
        raise FileNotFoundError(
            f"Workbook not found: {path}\n"
            "Update the corresponding path in the CONFIGURATION section."
        )
    xls = pd.ExcelFile(path)
    selected_sheet = sheet_name if sheet_name in xls.sheet_names else None
    if selected_sheet is None:
        # Do not silently choose an arbitrary sheet.
        raise ValueError(
            f"Sheet '{sheet_name}' not found in {path.name}. "
            f"Available sheets: {xls.sheet_names}"
        )
    return pd.read_excel(path, sheet_name=selected_sheet)


def normalize_ids(df, source_name):
    patno_col = find_column(df, ["PATNO"])
    if patno_col != "PATNO":
        df = df.rename(columns={patno_col: "PATNO"})
    df["PATNO"] = clean_patno(df["PATNO"])
    df = df.dropna(subset=["PATNO"]).copy()
    return df


def select_baseline_rows(df, source_name):
    """Filter EVENT_ID=BL when present; otherwise require unique PATNO."""
    event_col = find_column(df, ["EVENT_ID"], required=False)
    if event_col is not None:
        event = df[event_col].astype("string").str.strip().str.upper()
        baseline = df.loc[event.eq(BASELINE_EVENT)].copy()
    else:
        baseline = df.copy()
        warnings.warn(
            f"{source_name} has no EVENT_ID column; treating its rows as "
            "baseline-only and checking for duplicate PATNOs."
        )

    if baseline.empty:
        raise ValueError(f"No baseline ({BASELINE_EVENT}) rows found in {source_name}.")

    duplicated = baseline["PATNO"].duplicated(keep=False)
    if duplicated.any():
        examples = baseline.loc[duplicated, "PATNO"].drop_duplicates().head(10).tolist()
        raise ValueError(
            f"{source_name} contains multiple baseline rows per PATNO. "
            f"Examples: {examples}. Resolve sample/visit duplicates before clustering."
        )
    return baseline


def numeric_protein_matrix(df):
    """Return numeric assay columns, excluding identifiers and metadata."""
    excluded = {
        "PATNO", "EVENT_ID", "SUBJECT_ID", "VISIT_DATE", "SUBGROUP",
        "SAMPLE_ID", "PLATE_ID", "BATCH", "RUN_DATE",
    }
    cols = []
    for col in df.columns:
        upper = str(col).strip().upper()
        if upper in excluded or upper.endswith("_MISS"):
            continue
        cols.append(col)

    X = df[cols].apply(pd.to_numeric, errors="coerce")
    X = X.dropna(axis=1, how="all")
    if X.shape[1] == 0:
        raise ValueError("No numeric protein columns were detected.")
    return X


def build_pd_baseline_cohort(clinical):
    clinical = normalize_ids(clinical, "clinical workbook")
    event_col = find_column(clinical, ["EVENT_ID"])
    subgroup_col = find_column(clinical, ["subgroup"])

    event = clinical[event_col].astype("string").str.strip().str.upper()
    baseline = clinical.loc[event.eq(BASELINE_EVENT)].copy()

    if baseline.empty:
        raise ValueError("No baseline clinical records found.")

    baseline[subgroup_col] = baseline[subgroup_col].astype("string").str.strip()
    baseline = baseline.loc[baseline[subgroup_col].isin(PD_SUBGROUPS)].copy()

    if baseline["PATNO"].duplicated().any():
        duplicated = baseline.loc[
            baseline["PATNO"].duplicated(keep=False), "PATNO"
        ].drop_duplicates().head(10).tolist()
        raise ValueError(f"Duplicate PD baseline clinical records: {duplicated}")

    baseline = baseline.sort_values("PATNO").reset_index(drop=True)
    if baseline.empty:
        raise ValueError(
            "No participants matched PD_SUBGROUPS. Check subgroup spelling."
        )

    baseline = baseline.rename(columns={subgroup_col: "subgroup"})
    return baseline


def save_modality_cohort(raw_baseline, pd_cohort, modality):
    available = set(raw_baseline["PATNO"].dropna())
    pd_ids = set(pd_cohort["PATNO"])
    matched_ids = sorted(available.intersection(pd_ids))

    if len(matched_ids) < 10:
        raise ValueError(
            f"Only {len(matched_ids)} PD participants have {modality} data. "
            "Check the workbook, baseline filter, and subgroup labels."
        )

    cohort = pd_cohort.loc[pd_cohort["PATNO"].isin(matched_ids)].copy()
    raw = raw_baseline.loc[raw_baseline["PATNO"].isin(matched_ids)].copy()

    cohort = cohort.sort_values("PATNO").reset_index(drop=True)
    raw = raw.set_index("PATNO").loc[cohort["PATNO"]].reset_index()

    cohort[["PATNO", "subgroup"]].to_csv(
        COHORT_DIR / f"pd_{modality.lower()}_cohort.csv", index=False
    )
    return cohort, raw


# ============================================================
# 3. PROTEOMICS PREPROCESSING
# ============================================================

def preprocess_proteomics(raw, modality):
    print(f"\n--- Preprocessing {modality} ---")
    X = numeric_protein_matrix(raw)

    initial_n = X.shape[1]
    missingness = X.isna().mean(axis=0)
    keep = missingness <= MAX_MISSINGNESS
    X = X.loc[:, keep].copy()
    missingness = missingness.loc[keep]
    after_missingness = X.shape[1]

    if X.shape[1] == 0:
        raise ValueError(
            f"{modality}: no proteins remain at missingness <= "
            f"{MAX_MISSINGNESS:.0%}."
        )

    # KNN imputation is performed across participant profiles.
    imputer = KNNImputer(
        n_neighbors=min(KNN_NEIGHBORS, max(1, len(X) - 1)),
        weights=KNN_WEIGHTS,
    )
    imputed_array = imputer.fit_transform(X)
    X_imputed = pd.DataFrame(
        imputed_array, columns=X.columns, index=X.index
    )

    # Remove zero-variance proteins after imputation.
    variances = X_imputed.var(axis=0, ddof=0)
    variable_cols = variances[variances > 0].index.tolist()
    X_imputed = X_imputed[variable_cols]

    if X_imputed.shape[1] == 0:
        raise ValueError(f"{modality}: no variable proteins remain.")

    # Z-score each protein across participants.
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(X_imputed)
    X_scaled = pd.DataFrame(
        scaled_array, columns=X_imputed.columns, index=X_imputed.index
    )

    X_scaled.insert(0, "PATNO", raw["PATNO"].astype("string").to_numpy())
    X_scaled.to_csv(
        VIEW_DIR / f"pd_{modality.lower()}_zscored_proteins.csv",
        index=False,
    )

    summary = {
        "modality": modality,
        "n_participants": len(raw),
        "proteins_initial_numeric": initial_n,
        "proteins_after_missingness": after_missingness,
        "proteins_after_zero_variance": X_imputed.shape[1],
        "max_missingness_allowed": MAX_MISSINGNESS,
        "imputation": f"KNN (k={KNN_NEIGHBORS}, weights={KNN_WEIGHTS})",
    }
    return X_scaled, summary


# ============================================================
# 4. SPARSE PCA, K-MEANS, STABILITY, AND t-SNE
# ============================================================

def fit_sparse_pca(X, modality, n_components):
    max_components = min(X.shape[0] - 1, X.shape[1])
    if n_components > max_components:
        raise ValueError(
            f"{modality}: cannot fit {n_components} SparsePCA components; "
            f"maximum allowed by data dimensions is {max_components}."
        )

    model = SparsePCA(
        n_components=n_components,
        alpha=SPCA_ALPHA,
        ridge_alpha=SPCA_RIDGE_ALPHA,
        max_iter=SPCA_MAX_ITER,
        tol=SPCA_TOL,
        method="lars",
        n_jobs=-1,
        random_state=42,
    )
    scores = model.fit_transform(X)

    score_columns = [f"SPC{i+1}" for i in range(n_components)]
    scores_df = pd.DataFrame(scores, columns=score_columns)
    return model, scores_df


def run_kmeans_stability(scores, modality, n_components):
    all_rows = []
    all_assignments = []

    for k in K_VALUES:
        if k >= len(scores):
            continue

        labels_by_seed = []
        silhouettes = []

        for seed in RANDOM_SEEDS:
            model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=KMEANS_N_INIT,
                random_state=seed,
            )
            labels = model.fit_predict(scores)
            labels_by_seed.append(labels)

            if len(np.unique(labels)) > 1:
                silhouettes.append(
                    silhouette_score(scores, labels, metric="euclidean")
                )
            else:
                silhouettes.append(np.nan)

            if seed == 42:
                assignment = pd.DataFrame({
                    "PATNO": current_patnos,
                    "cluster": labels,
                })
                assignment["modality"] = modality
                assignment["n_components"] = n_components
                assignment["k"] = k
                assignment["seed"] = seed
                all_assignments.append(assignment)

        ari = [
            adjusted_rand_score(labels_by_seed[i], labels_by_seed[j])
            for i, j in combinations(range(len(labels_by_seed)), 2)
        ]
        seed42 = labels_by_seed[RANDOM_SEEDS.index(42)]
        cluster_sizes = pd.Series(seed42).value_counts().sort_index().to_dict()

        all_rows.append({
            "modality": modality,
            "n_components": n_components,
            "k": k,
            "mean_silhouette": float(np.nanmean(silhouettes)),
            "sd_silhouette": float(np.nanstd(silhouettes)),
            "mean_stability_ARI": float(np.mean(ari)),
            "sd_stability_ARI": float(np.std(ari)),
            "min_stability_ARI": float(np.min(ari)),
            "max_stability_ARI": float(np.max(ari)),
            "cluster_sizes_seed42": str(cluster_sizes),
        })

    return all_rows, all_assignments


def save_tsne_plot(scores, assignments, modality, n_components, k):
    perplexity = min(30.0, max(2.0, (len(scores) - 1) / 3.0))
    embedding = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=TSNE_RANDOM_STATE,
    ).fit_transform(scores)

    plot_df = pd.DataFrame({
        "TSNE1": embedding[:, 0],
        "TSNE2": embedding[:, 1],
        "cluster": assignments,
    })

    fig, ax = plt.subplots(figsize=(7, 5))
    for cluster in sorted(plot_df["cluster"].unique()):
        subset = plot_df.loc[plot_df["cluster"] == cluster]
        ax.scatter(
            subset["TSNE1"], subset["TSNE2"],
            label=f"Cluster {cluster}", alpha=0.8
        )
    ax.set_title(f"{modality} SparsePCA {n_components} components; k={k}")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        PLOT_DIR / f"{modality.lower()}_spca{n_components}_k{k}_tsne.png",
        dpi=300,
    )
    plt.close(fig)

    plot_df.insert(0, "PATNO", current_patnos)
    plot_df.to_csv(
        PLOT_DIR / f"{modality.lower()}_spca{n_components}_k{k}_tsne_coordinates.csv",
        index=False,
    )


# ============================================================
# 5. RUN ONE MODALITY
# ============================================================

def run_modality(modality, raw, cohort):
    global current_patnos
    current_patnos = cohort["PATNO"].astype("string").tolist()

    # Ensure protein rows follow the exact cohort order.
    raw = raw.set_index("PATNO").loc[current_patnos].reset_index()

    X, prep_summary = preprocess_proteomics(raw, modality)
    X.index = current_patnos

    summaries = []
    assignments = []

    for n_components in SPCA_COMPONENTS:
        print(f"{modality}: fitting SparsePCA with {n_components} components")
        spca, scores_df = fit_sparse_pca(X, modality, n_components)
        scores = scores_df.to_numpy()

        scores_out = scores_df.copy()
        scores_out.insert(0, "PATNO", current_patnos)
        scores_out.to_csv(
            SPCA_DIR / f"{modality.lower()}_sparsepca_{n_components}_scores.csv",
            index=False,
        )

        loadings = pd.DataFrame(
            spca.components_,
            columns=X.columns,
            index=[f"SPC{i+1}" for i in range(n_components)],
        )
        loadings.to_csv(
            SPCA_DIR / f"{modality.lower()}_sparsepca_{n_components}_loadings.csv"
        )

        rows, labels = run_kmeans_stability(
            scores, modality, n_components
        )
        summaries.extend(rows)
        assignments.extend(labels)

        # t-SNE is generated for the seed-42 clustering at each k.
        for assignment in labels:
            if assignment["seed"].iloc[0] == 42:
                k = int(assignment["k"].iloc[0])
                save_tsne_plot(
                    scores,
                    assignment["cluster"].to_numpy(),
                    modality,
                    n_components,
                    k,
                )

    pd.DataFrame([prep_summary]).to_csv(
        OUTPUT_DIR / f"{modality.lower()}_preprocessing_summary.csv",
        index=False,
    )
    return summaries, assignments


# ============================================================
# 6. MAIN
# ============================================================

def main():
    print("=" * 70)
    print("PD-ONLY, INDEPENDENT CSF AND PLASMA CLUSTERING")
    print("=" * 70)

    clinical = read_excel_checked(CLINICAL_FILE, CLINICAL_SHEET)
    clinical = normalize_ids(clinical, "clinical workbook")
    pd_baseline = build_pd_baseline_cohort(clinical)

    pd_baseline[["PATNO", "EVENT_ID", "subgroup"]].to_csv(
        COHORT_DIR / "pd_baseline_clinical_cohort.csv",
        index=False,
    )

    print(f"\nPD baseline participants in curated clinical workbook: {len(pd_baseline)}")
    print(pd_baseline["subgroup"].value_counts(dropna=False).to_string())

    csf = read_excel_checked(CSF_FILE, CSF_SHEET)
    csf = normalize_ids(csf, "CSF workbook")
    csf = select_baseline_rows(csf, "CSF workbook")

    plasma = read_excel_checked(PLASMA_FILE, PLASMA_SHEET)
    plasma = normalize_ids(plasma, "plasma workbook")
    plasma = select_baseline_rows(plasma, "plasma workbook")

    csf_cohort, csf_raw = save_modality_cohort(csf, pd_baseline, "CSF")
    plasma_cohort, plasma_raw = save_modality_cohort(plasma, pd_baseline, "Plasma")

    # Save modality-specific clinical characterization files.
    clinical_lookup = pd_baseline.set_index("PATNO")
    for modality, cohort in [("CSF", csf_cohort), ("Plasma", plasma_cohort)]:
        clinical_subset = clinical_lookup.loc[cohort["PATNO"]].reset_index()
        clinical_subset.to_csv(
            COHORT_DIR / f"pd_{modality.lower()}_clinical_characterization.csv",
            index=False,
        )

    overlap = set(csf_cohort["PATNO"]).intersection(set(plasma_cohort["PATNO"]))
    print("\nIndependent cohort sizes:")
    print(f"  PD-CSF:    {len(csf_cohort)}")
    print(f"  PD-plasma: {len(plasma_cohort)}")
    print(f"  Shared participants (reported only; not used to restrict either view): {len(overlap)}")

    csf_results, csf_assignments = run_modality("CSF", csf_raw, csf_cohort)
    plasma_results, plasma_assignments = run_modality("Plasma", plasma_raw, plasma_cohort)

    all_results = pd.DataFrame(csf_results + plasma_results)
    all_results = all_results.sort_values(
        ["modality", "mean_stability_ARI", "mean_silhouette"],
        ascending=[True, False, False],
    )
    all_results.to_csv(
        RESULT_DIR / "pd_modality_clustering_summary.csv", index=False
    )

    all_assignments = csf_assignments + plasma_assignments
    if all_assignments:
        pd.concat(all_assignments, ignore_index=True).to_csv(
            RESULT_DIR / "pd_modality_cluster_assignments_seed42.csv",
            index=False,
        )

    for modality in ["CSF", "Plasma"]:
        print(f"\nTop {modality} configurations:")
        subset = all_results.loc[all_results["modality"] == modality]
        print(subset[
            ["n_components", "k", "mean_silhouette", "mean_stability_ARI",
             "cluster_sizes_seed42"]
        ].head(10).to_string(index=False))

    print("\nFinished. Outputs saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
