# Predicting cognitive decline in Parkinson's disease from baseline data (PPMI)

## Objective
Predict each Parkinson's disease (PD) participant's annual rate of change in Montreal
Cognitive Assessment (MoCA) score from information available at the baseline visit, and
test whether **CSF alpha-synuclein** and a **PD polygenic risk score (PRS)** add predictive
value beyond demographic and clinical predictors.

**Outcome (`moca_slope_5y`):** each participant's ordinary least-squares slope of the
education-adjusted MoCA score on actual years since baseline, using assessments within
0–5.25 years (at least 3 assessments at 3 distinct times spanning at least 2 years).
Units: MoCA points/year; negative values indicate decline.

## Cohorts
- **Cohort A (clinical):** clinically diagnosed PD participants (PPMI `COHORT = 1`) with an
  eligible MoCA slope. Predictors: 18 baseline clinical and demographic variables
  (including baseline cognition, motor and non-motor scales, LRRK2/GBA carrier status).
- **Cohort B (matched biomarker):** the subset of Cohort A with baseline CSF alpha-synuclein
  (ELISA), the META5 PD polygenic risk score and genetic principal components. Five nested
  feature sets are compared on identical participants and cross-validation folds:
  M0 clinical + ancestry PCs 1–5 + CSF haemoglobin flag; M1 + log alpha-synuclein;
  M2 + PRS; M3 + both; M4 + APOE ε4 and CSF seed-amplification (SAA) status.

## Required data (not included)
Data are from the Parkinson's Progression Markers Initiative (PPMI) and are **not
redistributed here**. Download the following files from the PPMI database
(LONI Image and Data Archive) and place them in one folder:

| Expected filename | Content |
|---|---|
| `PPMI_Curated_Data_Cut_Public_20260810.xlsx` | Curated data cut (participant-visit data + data dictionary) |
| `ppmi_project_9000_csf.xlsx` | Project 9000 CSF Olink proteomics (inventory only) |
| `ppmi_project_9000_plasma.xlsx` | Project 9000 plasma Olink proteomics (inventory only) |
| `iu_genetic_consensus_20251025_14Dec2026.csv` | IU genetic consensus variant calls |
| `PPMI_Project_9001_20250624_14Dec2026.csv` | Project 9001 polygenic risk scores and genetic PCs |
| `Participant_Status_14Dec2026.csv` | Participant enrolment status |

Dates in the filenames identify the PPMI data release / download version used. Other
releases may differ in content and give different results. To check that your files are
the versions used here:
```bash
cd /path/to/PPMI/downloads && sha256sum -c /path/to/this/repo/input_files.sha256
```

**Obtaining access:** apply at https://www.ppmi-info.org/access-data-specimens/download-data,
accept the PPMI Data Use Agreement, and download the files from the PPMI section of the
LONI Image and Data Archive (https://ida.loni.usc.edu).

## Installation
```bash
conda env create -p ./env -f environment.yml
conda activate ./env
```

## Configuration
- **Input folder:** set `paths.raw_data_dir` in `config.yaml`, or
  `export PPMI_RAW_DIR=/path/to/PPMI/downloads`
- **Output folder:** by default outputs are written inside this repository (`data/`,
  `results/`, `figures/`, all git-ignored). To write them elsewhere:
  `export MOCA_OUTPUT_DIR=/path/to/outputs`
- **CPU use:** `compute.max_cpu_workers` in `config.yaml` (default 32 parallel workers,
  one numerical-library thread each, set by `run_all.sh`).
- **Random seed:** `reproducibility.random_seed` (42) is used for fold assignment, inner
  cross-validation, random forests, permutation importance and the bootstrap.

## Workflow
| Script | Purpose |
|---|---|
| `01_inventory.py` | Read all files, check linkage keys and duplicates, cache as Parquet |
| `02_assign_cv_folds.py` | Assign participants to outer cross-validation folds (5 repeats × 5 folds), before any outcome analysis |
| `03_eda.py` | Focused exploratory analysis: cohorts, MoCA follow-up, slope reliability, biomarker availability |
| `04_prepare_cohorts.py` | Compute MoCA slopes, define Cohorts A and B, build baseline features |
| `05_train_evaluate.py` | Repeated nested cross-validation of mean-only, Ridge and random-forest models; bootstrap comparisons; coefficients; permutation importance |
| `06_sensitivity_and_figures.py` | Sensitivity analyses (baseline-MoCA coupling, stricter eligibility, haemoglobin and ancestry restrictions) and summary figure |
| `modeling_utils.py`, `project_config.py` | Shared modelling functions and configuration loading |

All imputation, scaling, encoding and hyperparameter tuning are fitted inside training
folds only. The cross-validation folds are regenerated deterministically from the input
data and seed, so no split file is distributed.

## Reproducing the analysis
```bash
conda activate ./env
export PPMI_RAW_DIR=/path/to/PPMI/downloads
export MOCA_OUTPUT_DIR=/path/to/outputs     # optional
bash run_all.sh
```
`run_all.sh` runs the six scripts in order (about 10 minutes with 32 CPU cores).

## Generated outputs (local only)
- `data/interim/`, `data/processed/` — cached input tables, fold assignments and the
  analysis dataset (**participant-level**)
- `results/predictions/`, `results/models/` — out-of-fold predictions and per-fold model
  settings (**participant-level** / detailed)
- `results/tables/` — inventory, EDA, cohort, performance, biomarker-increment,
  coefficient, importance and sensitivity tables
- `figures/` — EDA figures and `final_figure_performance_increments.pdf/.png`

## Data-access and sharing restrictions
PPMI data are available only to approved users under the PPMI Data Use Agreement. Do not
commit or share raw data, processed data, participant identifiers, fold assignments,
predictions or other participant-level outputs. Check PPMI publication and data-sharing
policies before sharing any derived results.
