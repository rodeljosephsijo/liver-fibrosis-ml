# EDA summary (training set, n = 9795)

## Target

- Advanced fibrosis (LSM ≥ 9.7 kPa): **6.4%** (631 cases) → strongly imbalanced, so plain accuracy is misleading (always answering 'healthy' would score 93.6%). Evaluation focuses on sensitivity, NPV, ROC-AUC and PR-AUC.
- LSM is right-skewed (skew 8.8); log(LSM) skew 1.9, so the regression (tracking tool) is fitted on log(LSM).

## FIB-4 and its grey zone

- FIB-4 zones: low 71.1%, **grey 25.7%**, high 3.2% of adults.
- Advanced-fibrosis prevalence: low 4.7%, grey 8.7%, high 27.1%.
- **52% of all cases sit in FIB-4's *low-risk* zone** and 34% in the grey zone; only 13% are flagged high.
- FIB-4 correlates only weakly with measured stiffness (Spearman ρ = 0.12).
- NHANES is a general-population sample; clinic populations have more grey-zone patients (the 30–40 % in the literature).

## The AST/ALT ratio ("flipped ratio")

- AST/ALT > 1: advanced fibrosis in 4.9%; AST/ALT ≤ 1: 8.6%.
- In this general-population sample the flipped ratio is **not** a red flag on its own: most stiff livers here come with obesity and fatty liver, which raise ALT more than AST. The textbook signal (AST > ALT) belongs mainly to advanced cirrhosis and alcohol-related disease, which are rare in NHANES. The ratio is still offered to the model, which can use it in combination with other markers (see the SHAP plots).

## Largest differences, advanced fibrosis vs not (standardised mean difference)

| feature | median (no) | median (yes) | SMD |
|---|---|---|---|
| FLI | 51.93 | 93.96 | +1.09 |
| WAIST | 97.50 | 116.10 | +1.04 |
| WHTR | 0.58 | 0.69 | +0.99 |
| BMI | 28.00 | 34.80 | +0.87 |
| HSI | 37.00 | 45.37 | +0.85 |
| WEIGHT | 78.00 | 98.10 | +0.84 |
| WHR | 0.93 | 0.99 | +0.77 |
| HIP | 103.70 | 115.10 | +0.76 |
| ARM_CIRC | 32.80 | 37.10 | +0.71 |
| DIABETES_DX | 0.00 | 0.00 | +0.58 |
| HBA1C | 5.50 | 5.90 | +0.51 |
| TYG | 8.55 | 8.88 | +0.51 |
| GGT | 20.00 | 35.00 | +0.51 |
| FIB4 | 0.91 | 1.27 | +0.50 |
| ON_DIABETES_PILLS | 0.00 | 0.00 | +0.50 |

## Prevalence of advanced fibrosis by subgroup

- BMI category: <25: 2.2%, 25-30: 3.7%, 30-35: 6.8%, ≥35: 17.2%
- age group: 18-29: 2.5%, 30-39: 4.6%, 40-49: 4.7%, 50-59: 8.1%, 60-69: 9.1%, 70-80: 8.7%
- sex: Female: 5.4%, Male: 7.6%
- race / ethnicity: Mexican American: 6.5%, NH Asian: 3.0%, NH Black: 5.6%, NH White: 7.6%, Other Hispanic: 6.2%, Other/Multi: 6.2%
- survey cycle: 2017-2020: 5.8%, 2021-2023: 7.4%
- diagnosed diabetes: No: 4.8%, Yes: 17.2%

## Correlation with log(LSM)

FLI +0.37, WAIST +0.33, WEIGHT +0.32, HSI +0.31, BMI +0.31, WHTR +0.30, GGT +0.29, ARM_CIRC +0.29, WHR +0.27, ALT +0.24, HIP +0.23, URIC_ACID +0.22

## Missing data

- 29.7% of training rows have at least one missing predictor; the worst feature is LDH (12.1%).
- Filled by MICE (IterativeImputer: each missing value is predicted from the patient's other results), fitted on training folds only.

## Bias / balance checks

- Train vs test: max |SMD| = 0.067 (BILIRUBIN) — balanced.
- Survey-cycle shift (|SMD| > 0.1): SODIUM (-0.45), BICARBONATE (-0.39), OSMOLALITY (-0.36), CALCIUM (+0.36), ALP (+0.23), MCHC (+0.21), LEG_LEN (-0.19), AGE (+0.17), URIC_ACID (-0.16), LDH (+0.15), PLATELETS (+0.15), NEUT_PCT (+0.15), LYMPH_PCT (-0.14), RBC (-0.14), PULSE (+0.14), WBC (-0.12), HEMATOCRIT (-0.12), CHOLESTEROL (+0.11), BILIRUBIN (+0.11), AST_ALT (+0.11), MPV (-0.10)
- Race/ethnicity and income are **not** model inputs; they are kept only to audit fairness.
