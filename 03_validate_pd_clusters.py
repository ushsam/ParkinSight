
#!/usr/bin/env python3
"""
09_validate_pd_clusters.py

Validation for independently generated PD-CSF and PD-plasma clusters.

Workflow:
1. Load selected CSF and plasma cluster assignments.
2. Summarize cohort and cluster sizes.
3. Perform protein-level Kruskal-Wallis tests with BH-FDR correction.
4. Generate protein cluster means, SDs, and standardized profiles.
5. Compare CSF and plasma assignments using ARI.
6. Evaluate participant-resampling stability by refitting SparsePCA + KMeans.

Selected configurations:
    CSF: SparsePCA=5, k=4, seed=42
    Plasma: SparsePCA=3, k=4, seed=42

Resampling:
    - 10 initial iterations (increase after testing).
    - 80% participant subsampling without replacement.
    - SparsePCA and KMeans refitted for each subsample.
    - All participants receive predicted cluster assignments.
    - ARI compared against original reference assignments.

Important:
    This is participant-resampling sensitivity analysis, not classical
    bootstrap confidence interval estimation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.decomposition import SparsePCA
from sklearn.metrics import adjusted_rand_score
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = (
    PROJECT_ROOT /
    "Datasets/Processed/PD_Only/Validation"
)

CSF_DATA = (
    PROJECT_ROOT /
    "Datasets/Processed/PD_Only/Views/pd_csf_zscored_proteins.csv"
)

PLASMA_DATA = (
    PROJECT_ROOT /
    "Datasets/Processed/PD_Only/Views/pd_plasma_zscored_proteins.csv"
)

ASSIGNMENTS_FILE = (
    PROJECT_ROOT /
    "Datasets/Processed/PD_Only/Results/"
    "pd_modality_cluster_assignments_seed42.csv"
)

# Selected clustering configurations
CSF_COMPONENTS = 5
CSF_K = 4

PLASMA_COMPONENTS = 3
PLASMA_K = 4

SELECTED_SEED = 42

# SparsePCA settings: match the original clustering workflow
SPARSE_PCA_ALPHA = 1.0
SPARSE_PCA_RIDGE_ALPHA = 0.01
SPARSE_PCA_MAX_ITER = 1000
SPARSE_PCA_TOL = 1e-5

# Resampling settings
N_RESAMPLES = 10
SUBSAMPLE_FRACTION = 0.80
MIN_CLUSTER_N = 3


# ---------------------------------------------------------------------
# INPUT UTILITIES
# ---------------------------------------------------------------------

def read_csv(path: Path, label: str) -> pd.DataFrame:

    if not path.exists():
        raise FileNotFoundError(
            f"{label} file not found: {path}"
        )

    df = pd.read_csv(path)

    if "PATNO" not in df.columns:
        raise ValueError(
            f"{label} must contain PATNO."
        )

    df["PATNO"] = (
        df["PATNO"]
        .astype(str)
        .str.strip()
    )

    if df["PATNO"].duplicated().any():
        raise ValueError(
            f"{label} contains duplicate PATNO values."
        )

    return df


def select_assignments(
    path: Path,
    modality: str,
    n_components: int,
    k: int,
    seed: int,
) -> pd.DataFrame:

    if not path.exists():
        raise FileNotFoundError(
            f"Assignment file not found: {path}"
        )

    labels = pd.read_csv(path)

    required = {
        "PATNO",
        "cluster",
        "modality",
        "n_components",
        "k",
        "seed",
    }

    missing = required - set(labels.columns)

    if missing:
        raise ValueError(
            f"Missing assignment columns: {sorted(missing)}"
        )

    selected = labels.loc[
        labels["modality"].astype(str).str.upper().eq(
            modality.upper()
        )
        & pd.to_numeric(
            labels["n_components"],
            errors="coerce"
        ).eq(n_components)
        & pd.to_numeric(
            labels["k"],
            errors="coerce"
        ).eq(k)
        & pd.to_numeric(
            labels["seed"],
            errors="coerce"
        ).eq(seed),
        ["PATNO", "cluster"],
    ].copy()

    selected["PATNO"] = (
        selected["PATNO"]
        .astype(str)
        .str.strip()
    )

    if selected.empty:
        raise ValueError(
            f"No matching {modality} assignments found."
        )

    if selected["PATNO"].duplicated().any():
        raise ValueError(
            f"Duplicate PATNOs in selected {modality} assignments."
        )

    return selected


def prepare_view(
    data_path: Path,
    labels: pd.DataFrame,
    view: str,
):

    data = read_csv(
        data_path,
        f"{view} protein matrix"
    )

    labels = labels.copy()

    labels["cluster"] = (
        labels["cluster"]
        .astype(str)
    )

    feature_cols = [
        c for c in data.columns
        if c not in {"PATNO", "EVENT_ID"}
    ]

    numeric = data[feature_cols].apply(
        pd.to_numeric,
        errors="coerce"
    )

    numeric = numeric.loc[
        :,
        numeric.notna().any()
    ]

    if numeric.isna().any().any():
        raise ValueError(
            f"{view}: missing or nonnumeric protein values found. "
            "Use the already-imputed matrix."
        )

    X = numeric.to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError(
            f"{view}: infinite protein values found."
        )

    if numeric.shape[1] < 2:
        raise ValueError(
            f"{view}: insufficient numeric protein features."
        )

    data = pd.concat(
        [
            data[["PATNO"]].reset_index(drop=True),
            numeric.reset_index(drop=True),
        ],
        axis=1,
    )

    merged = data.merge(
        labels,
        on="PATNO",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != len(labels):
        missing = sorted(
            set(labels["PATNO"]) - set(data["PATNO"])
        )

        warnings.warn(
            f"{view}: {len(missing)} assigned participants "
            "are absent from the protein matrix."
        )

    if merged.empty:
        raise ValueError(
            f"{view}: no participant overlap."
        )

    if merged["cluster"].nunique() < 2:
        raise ValueError(
            f"{view}: fewer than two clusters."
        )

    return merged, numeric.columns.tolist()


# ---------------------------------------------------------------------
# MULTIPLE-TESTING CORRECTION
# ---------------------------------------------------------------------

def bh_adjust(p_values):

    p = np.asarray(
        p_values,
        dtype=float
    )

    adjusted = np.full(
        p.shape,
        np.nan
    )

    valid = np.isfinite(p)

    if valid.any():
        adjusted[valid] = multipletests(
            p[valid],
            method="fdr_bh"
        )[1]

    return adjusted


# ---------------------------------------------------------------------
# PROTEIN CHARACTERIZATION
# ---------------------------------------------------------------------

def summarize_view(
    view: str,
    merged: pd.DataFrame,
    features: list[str],
    out_dir: Path,
    min_cluster_n: int,
):

    counts = (
        merged.groupby("cluster")
        .size()
        .sort_index()
    )

    counts.rename("n").to_csv(
        out_dir /
        f"{view.lower()}_cluster_sizes.csv"
    )

    summary = {
        "view": view,
        "n_participants": int(len(merged)),
        "n_proteins": int(len(features)),
        "n_clusters": int(
            merged["cluster"].nunique()
        ),
        "cluster_sizes": json.dumps(
            {
                str(k): int(v)
                for k, v in counts.items()
            }
        ),
    }

    # Protein means
    means = (
        merged.groupby("cluster")[features]
        .mean()
        .T
    )

    means.index.name = "protein"

    means.to_csv(
        out_dir /
        f"{view.lower()}_protein_cluster_means.csv"
    )

    # Protein standard deviations
    sds = (
        merged.groupby("cluster")[features]
        .std()
        .T
    )

    sds.index.name = "protein"

    sds.to_csv(
        out_dir /
        f"{view.lower()}_protein_cluster_sds.csv"
    )

    # Kruskal-Wallis tests
    rows = []

    groups = {
        cluster: merged.loc[
            merged["cluster"] == cluster,
            features,
        ]
        for cluster in sorted(
            merged["cluster"].unique()
        )
    }

    for i, protein in enumerate(features):

        if i % 250 == 0:
            print(
                f"{view}: protein tests "
                f"{i}/{len(features)}",
                flush=True,
            )

        arrays = [
            group[protein].dropna().to_numpy()
            for group in groups.values()
        ]

        if any(
            len(a) < min_cluster_n
            for a in arrays
        ):
            stat, pvalue = np.nan, np.nan

        else:
            try:
                stat, pvalue = kruskal(*arrays)

            except ValueError:
                stat, pvalue = np.nan, np.nan

        rows.append({
            "protein": protein,
            "kruskal_statistic": stat,
            "p_value": pvalue,
        })

    tests = pd.DataFrame(rows)

    tests["fdr_q_value"] = bh_adjust(
        tests["p_value"].values
    )

    tests = tests.sort_values(
        ["fdr_q_value", "p_value"],
        na_position="last",
    )

    tests.to_csv(
        out_dir /
        f"{view.lower()}_protein_cluster_tests.csv",
        index=False,
    )

    # Standardize means across clusters for visualization
    row_sd = means.std(axis=1).replace(
        0,
        np.nan
    )

    means_z = means.sub(
        means.mean(axis=1),
        axis=0,
    ).div(
        row_sd,
        axis=0,
    )

    means_z.index.name = "protein"

    means_z.to_csv(
        out_dir /
        f"{view.lower()}_protein_cluster_means_cluster_z.csv"
    )

    return summary, tests


# ---------------------------------------------------------------------
# PARTICIPANT-RESAMPLING STABILITY
# ---------------------------------------------------------------------

def bootstrap_model_stability(
    view: str,
    merged: pd.DataFrame,
    features: list[str],
    n_components: int,
    k: int,
    alpha: float,
    n_resamples: int,
    fraction: float,
    seed: int,
    out_dir: Path,
):

    """
    Refit SparsePCA and KMeans on repeated participant subsamples.

    Each fitted model predicts cluster assignments for all participants.
    Predictions are compared with the original reference partition using ARI.

    This is participant-resampling sensitivity analysis, not classical
    bootstrap confidence interval estimation.
    """

    X = merged[features].to_numpy(
        dtype=float
    )

    reference = (
        merged["cluster"]
        .astype(str)
        .to_numpy()
    )

    n = len(merged)

    n_train = max(
        k * 2,
        int(round(n * fraction))
    )

    n_train = min(
        n_train,
        n - 1
    )

    if n_train <= k:
        raise ValueError(
            f"{view}: insufficient participants."
        )

    rng = np.random.default_rng(seed)

    records = []

    output_file = (
        out_dir /
        f"{view.lower()}_resampling_stability.csv"
    )

    print(
        f"\nStarting {view} resampling: "
        f"{n_resamples} iterations; "
        f"{n_train}/{n} participants per subsample.",
        flush=True,
    )

    start_time = time.time()

    for b in range(n_resamples):

        iteration_start = time.time()

        print(
            f"{view}: resample "
            f"{b + 1}/{n_resamples} starting...",
            flush=True,
        )

        idx = np.sort(
            rng.choice(
                n,
                size=n_train,
                replace=False,
            )
        )

        try:

            spca = SparsePCA(
                n_components=n_components,
                alpha=alpha,
                ridge_alpha=SPARSE_PCA_RIDGE_ALPHA,
                random_state=seed + b,
                max_iter=SPARSE_PCA_MAX_ITER,
                tol=SPARSE_PCA_TOL,
                n_jobs=1,
            )

            spca.fit(X[idx])

            Z_train = spca.transform(
                X[idx]
            )

            Z_all = spca.transform(X)

            km = KMeans(
                n_clusters=k,
                n_init=20,
                random_state=seed + b,
            )

            km.fit(Z_train)

            predicted = km.predict(Z_all)

            ari = adjusted_rand_score(
                reference,
                predicted,
            )

            status = "ok"

        except Exception as exc:

            ari = np.nan

            status = (
                f"failed: {type(exc).__name__}: {exc}"
            )

        elapsed = (
            time.time() - iteration_start
        )

        records.append({
            "view": view,
            "resample": b + 1,
            "n_train": n_train,
            "n_components": n_components,
            "k": k,
            "ari_vs_reference": ari,
            "elapsed_seconds": elapsed,
            "status": status,
        })

        # Incremental save after every iteration
        pd.DataFrame(records).to_csv(
            output_file,
            index=False,
        )

        print(
            f"{view}: resample {b + 1}/{n_resamples} "
            f"completed | ARI={ari:.4f} | "
            f"time={elapsed:.1f}s | {status}",
            flush=True,
        )

    total_time = (
        time.time() - start_time
    )

    results = pd.DataFrame(records)

    valid = results[
        "ari_vs_reference"
    ].dropna()

    summary = {
        "view": view,
        "n_resamples_requested": int(n_resamples),
        "n_resamples_successful": int(len(valid)),
        "mean_ari_vs_reference": (
            float(valid.mean())
            if len(valid) else np.nan
        ),
        "sd_ari_vs_reference": (
            float(valid.std(ddof=1))
            if len(valid) > 1 else np.nan
        ),
        "median_ari_vs_reference": (
            float(valid.median())
            if len(valid) else np.nan
        ),
        "min_ari_vs_reference": (
            float(valid.min())
            if len(valid) else np.nan
        ),
        "max_ari_vs_reference": (
            float(valid.max())
            if len(valid) else np.nan
        ),
        "total_runtime_seconds": total_time,
    }

    print(
        f"\n{view} resampling completed in "
        f"{total_time / 60:.2f} minutes.",
        flush=True,
    )

    return summary


# ---------------------------------------------------------------------
# CROSS-MODALITY COMPARISON
# ---------------------------------------------------------------------

def compare_modalities(
    csf: pd.DataFrame,
    plasma: pd.DataFrame,
    out_dir: Path,
):

    common = sorted(
        set(csf["PATNO"]) &
        set(plasma["PATNO"])
    )

    if len(common) < 2:
        print(
            "Not enough shared participants "
            "for cross-modality comparison."
        )
        return None

    c = (
        csf.set_index("PATNO")
        .loc[common, "cluster"]
        .astype(str)
    )

    p = (
        plasma.set_index("PATNO")
        .loc[common, "cluster"]
        .astype(str)
    )

    table = pd.crosstab(
        c.rename("CSF_cluster"),
        p.rename("Plasma_cluster"),
    )

    table.to_csv(
        out_dir /
        "csf_plasma_cluster_contingency.csv"
    )

    ari = adjusted_rand_score(c, p)

    pd.DataFrame({
        "PATNO": common,
        "CSF_cluster": c.to_numpy(),
        "Plasma_cluster": p.to_numpy(),
    }).to_csv(
        out_dir /
        "csf_plasma_shared_participant_assignments.csv",
        index=False,
    )

    return {
        "n_shared_participants": int(len(common)),
        "cross_modality_ari": float(ari),
    }


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Validate PD proteomic clusters."
    )

    parser.add_argument(
        "--view",
        choices=["CSF", "Plasma", "both"],
        default="both",
        help="Select which modality to process.",
    )

    parser.add_argument(
        "--resamples",
        type=int,
        default=N_RESAMPLES,
        help="Number of participant-resampling iterations.",
    )

    args = parser.parse_args()

    if args.resamples < 1:
        raise ValueError(
            "--resamples must be at least 1."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 72)
    print("PD PROTEOMICS CLUSTER VALIDATION")
    print("=" * 72)

    print(
        f"Output directory: {OUTPUT_DIR.resolve()}"
    )

    print(
        f"Resampling iterations: {args.resamples}"
    )

    # Load selected assignments
    csf_labels = select_assignments(
        ASSIGNMENTS_FILE,
        "CSF",
        CSF_COMPONENTS,
        CSF_K,
        SELECTED_SEED,
    )

    plasma_labels = select_assignments(
        ASSIGNMENTS_FILE,
        "Plasma",
        PLASMA_COMPONENTS,
        PLASMA_K,
        SELECTED_SEED,
    )

    # Load and prepare modalities
    csf, csf_features = prepare_view(
        CSF_DATA,
        csf_labels,
        "CSF",
    )

    plasma, plasma_features = prepare_view(
        PLASMA_DATA,
        plasma_labels,
        "Plasma",
    )

    print(
        f"\nCSF: n={len(csf)}, "
        f"proteins={len(csf_features)}"
    )

    print(
        csf["cluster"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        f"\nPlasma: n={len(plasma)}, "
        f"proteins={len(plasma_features)}"
    )

    print(
        plasma["cluster"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    selected_views = []

    if args.view in ("CSF", "both"):
        selected_views.append(
            (
                "CSF",
                csf,
                csf_features,
                CSF_COMPONENTS,
                CSF_K,
            )
        )

    if args.view in ("Plasma", "both"):
        selected_views.append(
            (
                "Plasma",
                plasma,
                plasma_features,
                PLASMA_COMPONENTS,
                PLASMA_K,
            )
        )

    summaries = []
    stability = []

    for (
        view,
        merged,
        features,
        n_components,
        k,
    ) in selected_views:

        print(
            f"\n{'=' * 60}\n"
            f"{view} VALIDATION\n"
            f"{'=' * 60}",
            flush=True,
        )

        # Protein characterization
        print(
            f"\n--- {view} protein characterization ---",
            flush=True,
        )

        summary, tests = summarize_view(
            view,
            merged,
            features,
            OUTPUT_DIR,
            MIN_CLUSTER_N,
        )

        summaries.append(summary)

        n_sig = int(
            (tests["fdr_q_value"] < 0.05).sum()
        )

        print(
            f"{view}: proteins with FDR q < 0.05: {n_sig}",
            flush=True,
        )

        # Participant resampling
        print(
            f"\n--- {view} participant-resampling stability ---",
            flush=True,
        )

        stab = bootstrap_model_stability(
            view=view,
            merged=merged,
            features=features,
            n_components=n_components,
            k=k,
            alpha=SPARSE_PCA_ALPHA,
            n_resamples=args.resamples,
            fraction=SUBSAMPLE_FRACTION,
            seed=SELECTED_SEED,
            out_dir=OUTPUT_DIR,
        )

        stability.append(stab)

        print(
            json.dumps(stab, indent=2),
            flush=True,
        )

    # Cross-modality comparison only when both modalities are processed
    if args.view == "both":

        print(
            "\n--- Cross-modality comparison ---",
            flush=True,
        )

        cross = compare_modalities(
            csf,
            plasma,
            OUTPUT_DIR,
        )

        if cross is not None:
            pd.DataFrame([cross]).to_csv(
                OUTPUT_DIR /
                "cross_modality_comparison.csv",
                index=False,
            )

        pd.DataFrame(summaries).to_csv(
            OUTPUT_DIR /
            "cohort_cluster_summary.csv",
            index=False,
        )

        pd.DataFrame(stability).to_csv(
            OUTPUT_DIR /
            "resampling_stability_summary.csv",
            index=False,
        )

    else:

        # Save modality-specific stability summary
        pd.DataFrame(stability).to_csv(
            OUTPUT_DIR /
            f"{args.view.lower()}_resampling_stability_summary.csv",
            index=False,
        )

        pd.DataFrame(summaries).to_csv(
            OUTPUT_DIR /
            f"{args.view.lower()}_cohort_cluster_summary.csv",
            index=False,
        )

    metadata = {
        "csf_components": CSF_COMPONENTS,
        "plasma_components": PLASMA_COMPONENTS,
        "csf_k": CSF_K,
        "plasma_k": PLASMA_K,
        "assignment_seed": SELECTED_SEED,
        "sparsepca_alpha": SPARSE_PCA_ALPHA,
        "sparsepca_ridge_alpha": SPARSE_PCA_RIDGE_ALPHA,
        "sparsepca_max_iter": SPARSE_PCA_MAX_ITER,
        "sparsepca_tol": SPARSE_PCA_TOL,
        "n_resamples": args.resamples,
        "subsample_fraction": SUBSAMPLE_FRACTION,
        "minimum_cluster_n_for_protein_tests": MIN_CLUSTER_N,
        "view_processed": args.view,
        "note": (
            "Cluster labels are treated as the reference solution. "
            "Participant-resampling measures sensitivity to cohort composition."
        ),
    }

    (
        OUTPUT_DIR /
        f"{args.view.lower()}_validation_run_metadata.json"
    ).write_text(
        json.dumps(metadata, indent=2)
    )

    print(
        "\n" + "=" * 72
    )

    print(
        f"VALIDATION OUTPUTS SAVED TO: "
        f"{OUTPUT_DIR.resolve()}"
    )

    print(
        "=" * 72
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            f"\nERROR: {exc}",
            file=sys.stderr,
        )

        raise
