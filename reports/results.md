# Test-set results (held-out 20 %)

The test set has been scored three times in total: (1) the XGBoost-only blend, (2) after a training-only rule added logistic regression, (3) this final version, after a training-only experiment adopted the LIV_FIB#2-style five-component blend and L1 tracking regressor. Every design choice was made on training data; no test result was used to choose between versions.

Test set: 2449 adults, 157 with advanced fibrosis (LSM ≥ 9.7 kPa, 6.4%). All thresholds and model settings were fixed on the training set before this evaluation.

## A. Triage tool (classification)

- ROC-AUC **0.835 (0.800–0.868)**, PR-AUC 0.371 (prevalence 0.064)
- At the pre-set threshold (risk ≥ 0.057, chosen for ≥ 80 % sensitivity on training data): **sensitivity 77.7% (70.7%–84.1%)**, specificity 75.9% (74.2%–77.6%), NPV 98.0%, PPV 18.1%, accuracy 76.0%, flagged 27.6% of people; Brier score 0.0489
- FIB-4 ≥ 1.30 on the same people: sensitivity 47.8%, specificity 72.7%, flagged 28.6%
- AUC gain over FIB-4: +0.182 (95 % CI +0.130 to +0.232)
- Of the 82 advanced-fibrosis cases that FIB-4 labels **low risk**, the model flags 62.

| method | AUC | PR_AUC | Sensitivity | Specificity | PPV | NPV | Flagged | Cases_missed |
|---|---|---|---|---|---|---|---|---|
| Silent Liver model (XGBoost + CatBoost + LightGBM + regressor + logistic) | 0.835 | 0.371 | 0.777 | 0.759 | 0.181 | 0.980 | 0.276 | 35.000 |
| Logistic regression alone (baseline) | 0.831 | 0.345 | 0.796 | 0.714 | 0.160 | 0.981 | 0.318 | 32.000 |
| FIB-4 ≥ 1.30 (standard rule-out cut) | 0.653 | 0.148 | 0.478 | 0.727 | 0.107 | 0.953 | 0.286 | 82.000 |
| FIB-4 > 2.67 (standard rule-in cut) | 0.653 | 0.148 | 0.134 | 0.976 | 0.273 | 0.943 | 0.031 | 136.000 |
| APRI (continuous score) | 0.634 | 0.161 | nan | nan | nan | nan | nan | nan |

### Operating points (cut-offs fixed on training data)

| operating point | cut-off | patients | Sensitivity | Specificity | PPV | NPV | Accuracy | F1 | Flagged_share | Missed |
|---|---|---|---|---|---|---|---|---|---|---|
| triage_80pct_sensitivity | 0.057 | all patients | 0.777 | 0.759 | 0.181 | 0.980 | 0.760 | 0.293 | 0.276 | 35 |
| triage_80pct_sensitivity | 0.057 | grey zone | 0.759 | 0.670 | 0.179 | 0.967 | 0.678 | 0.290 | 0.367 | 13 |
| youden_balanced | 0.057 | all patients | 0.777 | 0.759 | 0.181 | 0.980 | 0.760 | 0.293 | 0.276 | 35 |
| youden_balanced | 0.057 | grey zone | 0.759 | 0.670 | 0.179 | 0.967 | 0.678 | 0.290 | 0.367 | 13 |
| max_f1 | 0.191 | all patients | 0.459 | 0.939 | 0.341 | 0.962 | 0.909 | 0.391 | 0.086 | 85 |
| max_f1 | 0.191 | grey zone | 0.444 | 0.912 | 0.324 | 0.945 | 0.872 | 0.375 | 0.119 | 30 |
| default_0.5 | 0.500 | all patients | 0.172 | 0.995 | 0.692 | 0.946 | 0.942 | 0.276 | 0.016 | 130 |
| default_0.5 | 0.500 | grey zone | 0.185 | 0.989 | 0.625 | 0.928 | 0.920 | 0.286 | 0.026 | 44 |

## B. Grey-zone test (FIB-4 1.30–2.67)

- 624 test patients (25.5%) are in the FIB-4 grey zone; 54 have advanced fibrosis.
- FIB-4 cannot classify any of them. Its ranking inside the zone: AUC 0.494 (0.410–0.578).
- The model ranks them with AUC **0.766 (0.685–0.833)** (logistic baseline 0.773).
- It places **every** grey-zone patient in a clear tier: 36.7% high-risk, 63.3% low-risk.
- Sensitivity 75.9% (64.3%–86.9%), specificity 67.0% (63.2%–71.0%), **NPV 96.7% (94.7%–98.4%)**, PPV 17.9%, accuracy 67.8%.

| Model tier | Advanced fibrosis | No advanced fibrosis |
|---|---|---|
| High-risk tier | 41 | 188 |
| Low-risk tier | 13 | 382 |

Pathway *FIB-4 first, model for the grey zone*: sensitivity 39.5%, specificity 89.1%, flagged 12.7% (model for everyone: sensitivity 77.7%, specificity 75.9%).

## C. Tracking tool (regression)

- R² on log scale **0.239 (0.194–0.278)**, MAE 1.78 kPa (95 % CI 1.60–1.97), median absolute error 0.94 kPa, Spearman ρ 0.44
- Within ±2 kPa of the FibroScan value: **81.5%** of all patients, 75.8% of grey-zone patients (grey-zone median error 1.08 kPa, MAE 2.28 kPa)
- Predicted stiffness alone separates advanced fibrosis with AUC 0.824

| band | n | mean_actual | mean_predicted | MAE |
|---|---|---|---|---|
| <5 | 1185 | 3.99 | 4.86 | 0.94 |
| 5–7 | 852 | 5.76 | 5.26 | 0.92 |
| 7–9.7 | 255 | 7.90 | 6.02 | 2.31 |
| 9.7–15 | 94 | 11.75 | 6.80 | 5.34 |
| ≥15 | 63 | 29.47 | 8.11 | 21.49 |

## D. SHAP explanations

Top drivers of the triage risk (mean |SHAP|, log-odds): GGT 0.291, WAIST 0.268, WEIGHT 0.265, WHTR 0.264, FLI 0.253, HIP 0.227, FIB4 0.170, TG_HDL 0.136, ALT 0.135, AST 0.128

Figures: 33 (global triage), 34 (global tracking), 35 (two grey-zone patients).

## E. Fairness audit

| group | level | n | cases | AUC | Sensitivity | Specificity | Flagged | MAE_kPa |
|---|---|---|---|---|---|---|---|---|
| SEX | Female | 1284 | 68 | 0.839 | 0.735 | 0.799 | 0.230 | 1.468 |
| SEX | Male | 1165 | 89 | 0.828 | 0.809 | 0.714 | 0.326 | 2.116 |
| RACE_ETH | Mexican American | 259 | 15 | 0.887 | 0.800 | 0.734 | 0.297 | 1.586 |
| RACE_ETH | NH Asian | 229 | 9 | 0.957 | 0.889 | 0.918 | 0.114 | 1.323 |
| RACE_ETH | NH Black | 481 | 26 | 0.840 | 0.769 | 0.754 | 0.274 | 1.607 |
| RACE_ETH | NH White | 1113 | 83 | 0.802 | 0.747 | 0.733 | 0.303 | 1.955 |
| RACE_ETH | Other Hispanic | 233 | 13 | 0.810 | 0.769 | 0.777 | 0.253 | 1.811 |
| RACE_ETH | Other/Multi | 134 | 11 | 0.877 | 0.909 | 0.724 | 0.328 | 1.984 |
| AGE_GRP | 18-39 | 769 | 21 | 0.905 | 0.810 | 0.866 | 0.152 | 1.208 |
| AGE_GRP | 40-59 | 785 | 52 | 0.793 | 0.692 | 0.756 | 0.274 | 1.676 |
| AGE_GRP | 60-80 | 895 | 84 | 0.802 | 0.821 | 0.662 | 0.383 | 2.353 |
| CYCLE | 2017-2020 | 1450 | 84 | 0.847 | 0.798 | 0.755 | 0.277 | 1.648 |
| CYCLE | 2021-2023 | 999 | 73 | 0.822 | 0.753 | 0.765 | 0.273 | 1.962 |