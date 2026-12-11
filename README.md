### PD Proteomics Clustering: Reproducing the Analysis

This workflow uses baseline CSF and plasma proteomic data from the **Parkinson's Progression Markers Initiative (PPMI)** to identify exploratory molecular subgroups among participants with Parkinson's disease.

#### 1. Obtain PPMI Data

PPMI data are not included in this repository. Researchers must:

1. Visit the [PPMI website](https://www.ppmi-info.org/).
2. Register for an account.
3. Request access to the research datasets through the PPMI Data and Biospecimen portal.
4. Complete any required data-use agreements and access procedures.
5. Download the relevant clinical and proteomic datasets.

Access approval may be required before downloading research data.

#### 2. Required Input Files

The following datasets are required:

| File | Purpose |
|---|---|
| `PPMI_Curated_Data_Cut_Public_20260810.xlsx` | Clinical and demographic data, including baseline characteristics and longitudinal MoCA measurements. |
| `ppmi_project_9000_csf.xlsx` | CSF baseline proteomic measurements. |
| `ppmi_project_9000_plasma.xlsx` | Plasma baseline proteomic measurements. |

The filenames above correspond to the versions used in this analysis. PPMI may update its datasets, so newer downloads may require adjustments to the preprocessing workflow.

#### 3. Data Organization

After downloading the datasets, place them in the following directory structure:

```text
ParkinSight/
└── Datasets/
    └── Raw/
        ├── PPMI_Curated_Data_Cut_Public_20260810.xlsx
        ├── ppmi_project_9000_csf.xlsx
        └── ppmi_project_9000_plasma.xlsx
```

Do not upload restricted or participant-level PPMI data to a public repository.

#### 4. Reproduce the Analysis

1. Set up the Python environment and install the required dependencies.
2. Run the cohort selection and proteomic preprocessing scripts.
3. Generate the CSF and plasma feature matrices.
4. Run SparsePCA and K-means clustering.
5. Run cluster validation and cross-modality comparisons.
6. Run clinical and biomarker characterization.
7. Generate the longitudinal MoCA dataset.

The selected clustering configurations were:

| Modality | SparsePCA components | Clusters | Random seed |
|---|---:|---:|---:|
| CSF | 5 | 4 | 42 |
| Plasma | 3 | 4 | 42 |

Run the scripts from the project root directory to preserve the expected relative file paths.

#### 5. Reproducibility Notes

- CSF and plasma are processed and clustered independently.
- Clinical variables are used for post-clustering characterization, not as clustering inputs.
- t-SNE is used for visualization only.
- The longitudinal MoCA dataset combines participants with either CSF or plasma cluster assignments.
- Results may differ if newer PPMI data releases, different preprocessing settings, or different software versions are used.

For questions about PPMI data access, refer to the [official PPMI website](https://www.ppmi-info.org/).