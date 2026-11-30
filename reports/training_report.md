# Training report (training set only, 5-fold cross-validation)

- Training set: 9795 adults, 631 with advanced fibrosis (LSM ≥ 9.7 kPa, 6.4%)
- MICE imputation fitted inside each fold; 73 candidate predictors
- Feature selection by mean |SHAP| (classifier + regressor): kept **30** — FLI, GGT, FIB4, APRI, CHOLESTEROL, LEG_LEN, ARM_CIRC, AST, WAIST, WHTR, WEIGHT, BMI, PULSE, AGE, WHR, HBA1C, HSI, GLUCOSE, CPK, SBP, IRON, BILIRUBIN, HDL, HEIGHT, DIABETES_DX, MALE, DBP, RBC, LYMPH_PCT, MCHC
- CV AUC by number of features: k=10: 0.8488, k=15: 0.8515, k=20: 0.8533, k=25: 0.8588, k=30: 0.8606, k=40: 0.8609, k=73: 0.8593
- Random search: XGBoost classifier CV AUC 0.8620; XGBoost regressor (L2) CV R² 0.2974
- Optuna (TPE, LIV_FIB#2 approach): XGBoost CV AUC 0.8634, LightGBM 0.8641, CatBoost 0.8654, L1 regressor CV R² 0.2919
- Logistic regression (all 73 predictors, Yeo-Johnson scaled): C = 1.0, OOF AUC 0.8580
- Design check (not worse on overall AND grey-zone OOF AUC): previous 0.8672 / 0.8201, five-component 0.8687 / 0.8235 → **Five-component blend (final)**
- Final risk = sigmoid(-0.685 + 1.083 × blend), blend = equal-weight mean of the components' log-odds (regressor mapped to log-odds by -11.386 + 4.902 × prediction)
- Primary triage threshold: risk ≥ **0.0565** (≥ 80% sensitivity on out-of-fold predictions)

## Out-of-fold comparison (training data)

| model (OOF, train) | AUC | PR_AUC | AUC_grey_zone |
|---|---|---|---|
| XGBoost classifier, random search (previous) | 0.8620 | 0.3908 | 0.8155 |
| XGBoost classifier, Optuna | 0.8634 | 0.3853 | 0.8194 |
| CatBoost classifier, Optuna | 0.8654 | 0.4025 | 0.8181 |
| LightGBM classifier, Optuna | 0.8641 | 0.3976 | 0.8219 |
| XGBoost regressor (L2), calibrated | 0.8561 | 0.4090 | 0.8090 |
| Logistic regression alone (baseline) | 0.8580 | 0.4251 | 0.8101 |
| Previous design: XGBoost + regressor + logistic | 0.8672 | 0.4291 | 0.8201 |
| Five-component blend ★ final | 0.8687 | 0.4264 | 0.8235 |
| FIB-4 (no training) | 0.6431 | 0.1624 | 0.5464 |

## Operating points (out-of-fold, training data)

| operating point | threshold | Sensitivity | Specificity | PPV | NPV | Accuracy | F1 | Flagged_share |
|---|---|---|---|---|---|---|---|---|
| triage_80pct_sensitivity | 0.0565 | 0.8003 | 0.7782 | 0.1990 | 0.9826 | 0.7796 | 0.3187 | 0.2591 |
| youden_balanced | 0.0569 | 0.7987 | 0.7802 | 0.2002 | 0.9825 | 0.7814 | 0.3201 | 0.2571 |
| max_f1 | 0.1913 | 0.5261 | 0.9431 | 0.3892 | 0.9666 | 0.9163 | 0.4474 | 0.0871 |
| default_0.5 | 0.5000 | 0.2029 | 0.9920 | 0.6368 | 0.9476 | 0.9412 | 0.3077 | 0.0205 |

## Tracking tool: regressor comparison (out-of-fold, training data)

| regressor (OOF, train) | R2_log | MAE_kPa | MedianAE_kPa | Within_2kPa | Within_2kPa_grey | MedianAE_grey |
|---|---|---|---|---|---|---|
| XGBoost squared error (triage component) | 0.2980 | 1.7167 | 0.9548 | 0.8087 | 0.7628 | 1.1100 |
| XGBoost L1 / median loss ★ tracking tool | 0.2919 | 1.7110 | 0.9417 | 0.8154 | 0.7768 | 1.0671 |

Runtime: 992 s on 8 CPU threads.