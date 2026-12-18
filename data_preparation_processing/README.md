# Data preparation and preprocessing

Preprocessing pipeline for early sepsis prediction on MIMIC-IV hourly ICU data: predict sepsis onset within the next **6 hours** from up to **24 hours** of history.

> **No patient data is included in this repository.** MIMIC-IV requires credentialed PhysioNet access and a data use agreement. Only code and aggregate, non-identifying artifacts are shared.

## Contents

| File | Purpose |
| --- | --- |
| `01_Dataset_Audit.ipynb` | Dataset audit: schema, missingness, label consistency, class imbalance, patient/stay overlap across splits |
| `02_Data_Preprocessing.ipynb` | Leakage checks, row filtering, feature selection, cleaning, train-only normalization, sliding-window index generation |
| `03_Dataset_Verification.ipynb` | Independent verification of the saved dataset against the raw files (66 automated checks) |
| `artifacts/scaler_stats.json` | Train-only clipping bounds, means and standard deviations, care-unit levels, feature list, pipeline config |
| `artifacts/class_weight.json` | Positive-class weight computed on train sequences |
| `artifacts/manifest.json` | File hashes, package versions, verification results |
| `artifacts/table1_cohort.csv` | Aggregate cohort counts per split |

## Input data

Partially preprocessed MIMIC-IV hourly data: 96 Parquet files, 2,673,980 patient-hour rows, 90 columns, in three pre-defined patient-level splits. Expected layout:

    sepsis_split/
      train/*.parquet
      validation/*.parquet
      test/*.parquet

## How to run

1. Place `sepsis_split.zip` in Google Drive at `MyDrive/DeepSepsis/` (or edit the paths in the CONFIG cell).
2. Run `01_Dataset_Audit.ipynb`, then `02_Data_Preprocessing.ipynb`, then `03_Dataset_Verification.ipynb`, each top to bottom.
3. Processed arrays are written to `MyDrive/DeepSepsis/processed/` (not tracked in git).

## Key design decisions

- **Task:** label = 1 if `0 < hours_to_onset <= 6`, otherwise 0.
- **Window:** up to 24 hourly steps, left-padded, with an attention mask. Stride 1 hour. Windows contain only the prediction hour and earlier hours of the same stay.
- **Minimum history:** 6 hours (primary). Sensitivity analyses planned for 1, 12 and 24 hours.
- **Excluded from model inputs:** identifiers, `batch_id`, `split`, `timestamp`, `hours_to_onset`, `is_sepsis_stay`, the 12h and 24h labels, `sofa_24h`, `hour`, `hours_since_icu_admission`.
- **Target rows:** rows without 6 hours of follow-up in non-septic stays are not used as prediction targets (they remain available as history). The source data contains no rows at or after sepsis onset.
- **Imputation:** the source data was already imputed. Verified as last-observation-carried-forward for up to 24 hours, then fixed default constants. No backward fill was found. Observation masks and causal "hours since last observation" features (capped at 24) are provided.
- **Normalization:** values clipped at train 0.1 and 99.9 percentiles, then z-scored with train-only statistics (observed values only where a mask exists). Care unit is one-hot encoded using train categories.
- **Final input size:** F = 124 features.

## Resulting dataset

| Split | Sequences | Positive | Prevalence |
| --- | --- | --- | --- |
| Train | 1,541,034 | 18,891 | 1.23% |
| Validation | 332,605 | 3,862 | 1.16% |
| Test | 323,373 | 3,826 | 1.18% |

Positive-class weight (neg/pos, train): 80.58.

## Verification

`03_Dataset_Verification.ipynb` reloads the saved arrays and re-derives labels, window boundaries, feature values and scaler statistics from the raw files, then screens for leakage. All 66 checks pass. A logistic regression on prediction-hour features reaches AUROC 0.775 (validation) and 0.751 (test), and a shuffled-label control centres on 0.50. These are sanity checks, not model results.

## Known limitations

- Sepsis labels and onset times were inherited from the source dataset. The original Sepsis-3 label-generation procedure is not verified here.
- First-hour and long-gap default values are fixed constants from the source pipeline; their derivation is not verified.
- Available history length is strongly associated with sepsis risk (positive rate about 3.7% at 6 to 11 hours of history versus 0.6% at 24 hours; history length alone gives AUROC about 0.70). Results should be reported stratified by history length, and the effect of the follow-up filter is under sensitivity analysis.
- Single-centre data (MIMIC-IV); no external validation yet.
