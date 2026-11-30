"""
03_train.py - Train the Silent Liver ML Model on the TRAINING SET ONLY.

    1. MICE imputation (IterativeImputer) - fitted inside every CV fold on that fold's training part
    2. Feature selection - rank features by mean |SHAP| of fold models, keep the smallest top-k whose
       CV AUC is within 0.002 of the best
    3. Random search for the XGBoost classifier and the XGBoost squared-error regressor (log LSM)
    4. Optuna (TPE) tuning, as in the LIV_FIB#2 project, for an XGBoost, a CatBoost and a LightGBM classifier and
       for an L1 / median-loss XGBoost regressor (the tracking tool)
    5. Five-component triage blend: equal-weight mean of the log-odds of the three Optuna classifiers, the calibrated
       squared-error regressor and a logistic regression on all predictors; kept only if it is not worse than the
       previous design (XGBoost + regressor + logistic) on overall AND grey-zone out-of-fold AUC; then a 2-parameter
       recalibration so the risk is a realistic probability
    6. Operating points from out-of-fold predictions: primary = highest cut-off with >= 80 % sensitivity; also
       Youden-balanced, max-F1 and the default 0.5

The test set is NOT read here. It is used only in 04_evaluate.py.
Runs on CPU only (GPU acceleration needs an NVIDIA/CUDA card); ~20 min on a 4-core i3-12100F.
Note: LightGBM 4.7.0 crashes with numpy 2.5 on Windows; LightGBM 4.6.0 works (see requirements.txt).

Outputs: models/silent_liver_model.joblib, models/baseline_logistic.joblib,
         reports/training_report.md, reports/training_summary.json, reports/figures/20_feature_selection.png
"""
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import optuna
import shap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (activates IterativeImputer)
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer
from xgboost import XGBClassifier, XGBRegressor

from liver_utils import RANDOM_STATE, SilentLiverModel, binary_metrics, feature_columns, sigmoid, to_markdown, tree_margin

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA, REP, FIG, MOD = ROOT / "data" / "processed", ROOT / "reports", ROOT / "reports" / "figures", ROOT / "models"
for d in (FIG, MOD):
    d.mkdir(parents=True, exist_ok=True)

N_THREADS = os.cpu_count() or 4
N_CANDIDATES = 30          # random-search candidates per model
BLEND_WEIGHT = 0.5         # fixed (not tuned) weight of the classifier in the blend
SENS_TARGET = 0.80         # pre-specified sensitivity for the triage threshold
K_GRID = [10, 15, 20, 25, 30, 40]
K_TOLERANCE = 0.002

BLUE, ORANGE, INK, INK2, MUTED, GRID, AXIS, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": MUTED,
                     "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2})

t_start = time.time()
train = pd.read_csv(DATA / "train.csv")
FEATURES = feature_columns(train)
y = train["ADVANCED_FIBROSIS"].values
y_lsm = train["LOG_LSM"].values
grey = (train["FIB4_ZONE"] == "grey").values
print(f"Training set: {len(train)} adults, {y.sum()} with advanced fibrosis ({y.mean():.1%}), {len(FEATURES)} candidate predictors")
print(f"CPU threads used: {N_THREADS}")

XGB_SPACE = {"n_estimators": randint(200, 1000), "learning_rate": loguniform(0.01, 0.1), "max_depth": randint(2, 6),
             "min_child_weight": randint(1, 30), "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.4, 0.6),
             "reg_lambda": loguniform(0.1, 20), "reg_alpha": loguniform(1e-3, 5), "gamma": uniform(0, 1)}
DEFAULT = dict(n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.7, min_child_weight=5)


def xgb_clf(**p):
    return XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=N_THREADS, **p)


def xgb_reg(**p):
    return XGBRegressor(tree_method="hist", random_state=RANDOM_STATE, n_jobs=N_THREADS, **p)


def mice():
    # "Smart imputation": each missing value is predicted from the patient's other results (BayesianRidge chained equations)
    return IterativeImputer(max_iter=10, random_state=RANDOM_STATE)


def calibrate(reg_pred, y_true):
    """Map regressor output (log kPa) to log-odds of advanced fibrosis: logit = a + b * pred."""
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(reg_pred.reshape(-1, 1), y_true)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def sens_threshold(p, y_true, target):
    """Highest probability cut-off that still flags >= target of the true cases."""
    pos = np.sort(p[y_true == 1])[::-1]
    return float(pos[int(np.ceil(target * len(pos))) - 1])


# ============================================================================ 1. MICE inside each fold
cv = list(StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(train, y))
folds = []
for i, (a, b) in enumerate(cv):
    imp = mice().fit(train.iloc[a][FEATURES])
    folds.append((a, b, pd.DataFrame(imp.transform(train.iloc[a][FEATURES]), columns=FEATURES),
                  pd.DataFrame(imp.transform(train.iloc[b][FEATURES]), columns=FEATURES)))
print(f"[1] MICE fitted inside 5 folds ({time.time()-t_start:.0f}s)")


def oof_predictions(cols, clf_params, reg_params):
    m_c, p_r = np.zeros(len(train)), np.zeros(len(train))
    fold_auc, fold_r2 = [], []
    for a, b, Xa, Xb in folds:
        if clf_params is not None:
            m_c[b] = xgb_clf(**clf_params).fit(Xa[cols], y[a]).predict(Xb[cols], output_margin=True)
            fold_auc.append(roc_auc_score(y[b], m_c[b]))
        if reg_params is not None:
            p_r[b] = xgb_reg(**reg_params).fit(Xa[cols], y_lsm[a]).predict(Xb[cols])
            fold_r2.append(r2_score(y_lsm[b], p_r[b]))
    return m_c, p_r, np.mean(fold_auc) if fold_auc else None, np.mean(fold_r2) if fold_r2 else None


def blend(m_c, p_r):
    a_, b_ = calibrate(p_r, y)
    return BLEND_WEIGHT * m_c + (1 - BLEND_WEIGHT) * (a_ + b_ * p_r)


# ============================================================================ 2. feature selection by SHAP
imp_c, imp_r = np.zeros(len(FEATURES)), np.zeros(len(FEATURES))
for a, b, Xa, Xb in folds:
    sc = shap.TreeExplainer(xgb_clf(**DEFAULT).fit(Xa, y[a]))(Xb).values
    sr = shap.TreeExplainer(xgb_reg(**DEFAULT).fit(Xa, y_lsm[a]))(Xb).values
    imp_c += np.abs(sc).mean(axis=0) / np.abs(sc).mean(axis=0).sum()
    imp_r += np.abs(sr).mean(axis=0) / np.abs(sr).mean(axis=0).sum()
ranking = pd.Series((imp_c + imp_r) / (2 * len(folds)), index=FEATURES).sort_values(ascending=False)

curve = {}
for k in K_GRID + [len(FEATURES)]:
    m_c, p_r, _, _ = oof_predictions(list(ranking.index[:k]), DEFAULT, DEFAULT)
    curve[k] = roc_auc_score(y, blend(m_c, p_r))
    print(f"    top-{k:2d} features: CV AUC (blend) {curve[k]:.4f}")
best = max(curve.values())
K = min(k for k, v in curve.items() if v >= best - K_TOLERANCE)
SELECTED = list(ranking.index[:K])
print(f"[2] Selected {K} features ({time.time()-t_start:.0f}s): {SELECTED}")

# ============================================================================ 3. tune classifier and regressor
def tune(kind):
    best_score, best_params = -np.inf, None
    for i, params in enumerate(ParameterSampler(XGB_SPACE, n_iter=N_CANDIDATES, random_state=RANDOM_STATE + (kind == "reg"))):
        params = {k: (int(v) if k in ("n_estimators", "max_depth", "min_child_weight") else float(v)) for k, v in params.items()}
        _, _, auc, r2 = oof_predictions(SELECTED, params if kind == "clf" else None, params if kind == "reg" else None)
        score = auc if kind == "clf" else r2
        if score > best_score:
            best_score, best_params = score, params
        if (i + 1) % 10 == 0:
            print(f"    {kind}: {i+1}/{N_CANDIDATES} candidates, best CV {'AUC' if kind == 'clf' else 'R2'} {best_score:.4f} ({time.time()-t_start:.0f}s)")
    return best_params, best_score


clf_params, clf_cv = tune("clf")
reg_params, reg_cv = tune("reg")
print(f"[3] Tuned: classifier CV AUC {clf_cv:.4f} | regressor CV R2 (log LSM) {reg_cv:.4f}")

# ============================================================================ 4. Optuna tuning of the extra boosters (LIV_FIB#2 approach)
# Same 5 folds and fold-wise MICE as above; objective = pooled out-of-fold ROC-AUC (R² for the L1 regressor).
# Search spaces, trial counts and seeds are identical to the training-only experiment that chose this design.
optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_cat(p):
    return CatBoostClassifier(**p, bootstrap_type="Bernoulli", verbose=0, random_seed=RANDOM_STATE, thread_count=N_THREADS)


def make_lgb(p):
    return LGBMClassifier(**p, subsample_freq=1, verbose=-1, random_state=RANDOM_STATE, n_jobs=N_THREADS)


def make_reg_l1(p):
    return XGBRegressor(**p, objective="reg:absoluteerror", tree_method="hist", random_state=RANDOM_STATE, n_jobs=N_THREADS)


def oof_margin(make):
    m = np.zeros(len(train))
    for a, b, Xa, Xb in folds:
        m[b] = tree_margin(make().fit(Xa[SELECTED], y[a]), Xb[SELECTED])
    return m


def oof_reg(make):
    p = np.zeros(len(train))
    for a, b, Xa, Xb in folds:
        p[b] = make().fit(Xa[SELECTED], y_lsm[a]).predict(Xb[SELECTED])
    return p


def obj_xgb(t):
    p = dict(n_estimators=t.suggest_int("n_estimators", 150, 1000), max_depth=t.suggest_int("max_depth", 2, 6),
             learning_rate=t.suggest_float("learning_rate", 0.01, 0.12, log=True), subsample=t.suggest_float("subsample", 0.6, 0.95),
             colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 0.95), min_child_weight=t.suggest_int("min_child_weight", 1, 30),
             gamma=t.suggest_float("gamma", 0.0, 2.0), reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
             reg_lambda=t.suggest_float("reg_lambda", 1e-2, 20, log=True), scale_pos_weight=t.suggest_float("scale_pos_weight", 1.0, 6.5))
    return roc_auc_score(y, oof_margin(lambda: xgb_clf(**p)))


def obj_lgb(t):
    p = dict(n_estimators=t.suggest_int("n_estimators", 80, 800), max_depth=t.suggest_int("max_depth", 2, 6),
             num_leaves=t.suggest_int("num_leaves", 4, 32), learning_rate=t.suggest_float("learning_rate", 0.01, 0.12, log=True),
             subsample=t.suggest_float("subsample", 0.6, 0.95), colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 0.95),
             min_child_samples=t.suggest_int("min_child_samples", 10, 100), reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
             reg_lambda=t.suggest_float("reg_lambda", 1e-2, 20, log=True), scale_pos_weight=t.suggest_float("scale_pos_weight", 1.0, 6.5))
    return roc_auc_score(y, oof_margin(lambda: make_lgb(p)))


def obj_cat(t):
    p = dict(iterations=t.suggest_int("iterations", 150, 700), depth=t.suggest_int("depth", 3, 6),
             learning_rate=t.suggest_float("learning_rate", 0.01, 0.12, log=True), l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 25, log=True),
             random_strength=t.suggest_float("random_strength", 0.1, 5.0), subsample=t.suggest_float("subsample", 0.6, 0.95),
             scale_pos_weight=t.suggest_float("scale_pos_weight", 1.0, 6.5))
    return roc_auc_score(y, oof_margin(lambda: make_cat(p)))


def obj_reg_l1(t):
    p = dict(n_estimators=t.suggest_int("n_estimators", 200, 1200), max_depth=t.suggest_int("max_depth", 2, 6),
             learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True), subsample=t.suggest_float("subsample", 0.6, 0.95),
             colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 0.95), min_child_weight=t.suggest_int("min_child_weight", 1, 30),
             reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True), reg_lambda=t.suggest_float("reg_lambda", 1e-2, 20, log=True))
    return r2_score(y_lsm, oof_reg(lambda: make_reg_l1(p)))


def run_study(fn, n_trials, label):
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    st.optimize(fn, n_trials=n_trials)
    print(f"    Optuna {label}: best CV {st.best_value:.4f} ({time.time()-t_start:.0f}s)")
    return st.best_params, st.best_value


XGB_OPT, xgb_opt_cv = run_study(obj_xgb, 60, "XGBoost classifier")
LGB_OPT, lgb_cv = run_study(obj_lgb, 60, "LightGBM classifier")
CAT_OPT, cat_cv = run_study(obj_cat, 45, "CatBoost classifier")
REG_L1, reg_l1_cv = run_study(obj_reg_l1, 40, "XGBoost L1 regressor (R2)")
print(f"[4] Optuna tuning done ({time.time()-t_start:.0f}s)")

# ============================================================================ 5. out-of-fold components, blend, recalibration
m_c, p_r, _, _ = oof_predictions(SELECTED, clf_params, reg_params)       # random-search XGBoost classifier + L2 regressor
cal_a, cal_b = calibrate(p_r, y)
m_reg = cal_a + cal_b * p_r
m_xgb, m_cat, m_lgb = oof_margin(lambda: xgb_clf(**XGB_OPT)), oof_margin(lambda: make_cat(CAT_OPT)), oof_margin(lambda: make_lgb(LGB_OPT))
p_track = oof_reg(lambda: make_reg_l1(REG_L1))

# logistic regression on all predictors (same folds, same MICE) - blend component AND stand-alone comparison baseline
best_c, best_auc = None, -np.inf
for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
    lg = np.zeros(len(train))
    for a, b, Xa, Xb in folds:
        lg[b] = make_pipeline(PowerTransformer(), LogisticRegression(C=C, max_iter=5000)).fit(Xa, y[a]).decision_function(Xb)
    if roc_auc_score(y, lg) > best_auc:
        best_c, best_auc, m_lin = C, roc_auc_score(y, lg), lg
base_oof = sigmoid(m_lin)
base_threshold = sens_threshold(base_oof, y, SENS_TARGET)

# Design chosen beforehand by a training-only experiment on independent folds (3 x 5-fold CV): previous design
# (XGBoost + regressor + logistic) vs the LIV_FIB#2-style five-component blend. Sanity check here: keep the new
# design only if it is not worse on overall AND grey-zone out-of-fold AUC; otherwise fall back to the previous design.
prev = (m_c + m_reg + m_lin) / 3
new = (m_xgb + m_cat + m_lgb + m_reg + m_lin) / 5
auc_prev, auc_new = roc_auc_score(y, prev), roc_auc_score(y, new)
gauc_prev, gauc_new = roc_auc_score(y[grey], prev[grey]), roc_auc_score(y[grey], new[grey])
USE_NEW = auc_new >= auc_prev and gauc_new >= gauc_prev
blend_oof = new if USE_NEW else prev
print(f"[5] Previous design AUC {auc_prev:.4f} / grey {gauc_prev:.4f} | five-component blend AUC {auc_new:.4f} / grey {gauc_new:.4f} -> "
      f"{'five-component blend' if USE_NEW else 'previous design kept'}")

# monotone 2-parameter recalibration (the tuned boosters use class weighting, which inflates raw log-odds)
rc = LogisticRegression(C=1e6, max_iter=1000).fit(blend_oof.reshape(-1, 1), y)
RECAL = (float(rc.intercept_[0]), float(rc.coef_[0, 0]))
oof_risk = sigmoid(RECAL[0] + RECAL[1] * blend_oof)

# ============================================================================ 6. operating points (all from training out-of-fold predictions)
threshold = sens_threshold(oof_risk, y, SENS_TARGET)
grid = np.unique(np.quantile(oof_risk, np.linspace(0.001, 0.999, 999)))
youden = [binary_metrics(y, oof_risk >= t) for t in grid]
OPERATING_POINTS = {
    "triage_80pct_sensitivity": threshold,
    "youden_balanced": float(grid[int(np.argmax([m["Sensitivity"] + m["Specificity"] for m in youden]))]),
    "max_f1": float(grid[int(np.argmax([m["F1"] for m in youden]))]),
    "default_0.5": 0.5,
}
print(f"[6] Operating points: " + ", ".join(f"{k} {v:.4f}" for k, v in OPERATING_POINTS.items()))

# ============================================================================ final fit on the whole training set
imputer = mice().fit(train[FEATURES])
X_full = pd.DataFrame(imputer.transform(train[FEATURES]), columns=FEATURES)
baseline = make_pipeline(PowerTransformer(), LogisticRegression(C=best_c, max_iter=5000)).fit(X_full, y)
XS = X_full[SELECTED]
clfs = ({"XGBoost": xgb_clf(**XGB_OPT).fit(XS, y), "CatBoost": make_cat(CAT_OPT).fit(XS, y), "LightGBM": make_lgb(LGB_OPT).fit(XS, y)}
        if USE_NEW else {"XGBoost": xgb_clf(**clf_params).fit(XS, y)})
model = SilentLiverModel(imputer, FEATURES, SELECTED, clfs, xgb_reg(**reg_params).fit(XS, y_lsm), cal_a, cal_b, baseline,
                         make_reg_l1(REG_L1).fit(XS, y_lsm), RECAL, threshold, OPERATING_POINTS)
joblib.dump(model, MOD / "silent_liver_model.joblib")
joblib.dump({"imputer": imputer, "features": FEATURES, "model": baseline, "threshold": base_threshold}, MOD / "baseline_logistic.joblib")

# ============================================================================ report (training data only)
fib4 = train["FIB4"].values
fib4_ok = ~np.isnan(fib4)
FINAL_NAME = "Five-component blend (final)" if USE_NEW else "Previous design (final)"
rows = []
for name, s in [("XGBoost classifier, random search (previous)", m_c), ("XGBoost classifier, Optuna", m_xgb),
                ("CatBoost classifier, Optuna", m_cat), ("LightGBM classifier, Optuna", m_lgb),
                ("XGBoost regressor (L2), calibrated", m_reg), ("Logistic regression alone (baseline)", m_lin),
                ("Previous design: XGBoost + regressor + logistic", prev),
                ("Five-component blend" + (" ★ final" if USE_NEW else ""), new)]:
    rows.append({"model (OOF, train)": name, "AUC": roc_auc_score(y, s), "PR_AUC": average_precision_score(y, s),
                 "AUC_grey_zone": roc_auc_score(y[grey], s[grey])})
rows.append({"model (OOF, train)": "FIB-4 (no training)", "AUC": roc_auc_score(y[fib4_ok], fib4[fib4_ok]),
             "PR_AUC": average_precision_score(y[fib4_ok], fib4[fib4_ok]),
             "AUC_grey_zone": roc_auc_score(y[grey & fib4_ok], fib4[grey & fib4_ok])})
cmp = pd.DataFrame(rows)


def reg_row(name, pred_log):
    lsm, pk = np.exp(y_lsm), np.exp(pred_log)
    e = np.abs(lsm - pk)
    return {"regressor (OOF, train)": name, "R2_log": r2_score(y_lsm, pred_log), "MAE_kPa": e.mean(), "MedianAE_kPa": np.median(e),
            "Within_2kPa": (e <= 2).mean(), "Within_2kPa_grey": (e[grey] <= 2).mean(), "MedianAE_grey": np.median(e[grey])}


reg_cmp = pd.DataFrame([reg_row("XGBoost squared error (triage component)", p_r),
                        reg_row("XGBoost L1 / median loss ★ tracking tool", p_track)])
op_rows = pd.DataFrame([{"operating point": k, "threshold": v, **{m: binary_metrics(y, oof_risk >= v)[m]
                         for m in ("Sensitivity", "Specificity", "PPV", "NPV", "Accuracy", "F1", "Flagged_share")}}
                        for k, v in OPERATING_POINTS.items()])
op = binary_metrics(y, oof_risk >= threshold)
summary = {"n_train": int(len(train)), "cases": int(y.sum()), "selected_features": SELECTED, "k_curve": curve,
           "feature_ranking": ranking.round(5).to_dict(), "clf_params": clf_params, "reg_params": reg_params,
           "clf_cv_auc": clf_cv, "reg_cv_r2_log": reg_cv,
           "optuna": {"xgb_clf": [XGB_OPT, xgb_opt_cv], "lgb_clf": [LGB_OPT, lgb_cv], "cat_clf": [CAT_OPT, cat_cv], "xgb_reg_l1": [REG_L1, reg_l1_cv]},
           "blend": {"uses_five_component_blend": USE_NEW, "a": cal_a, "b": cal_b, "recalibration": RECAL,
                     "oof_previous": {"AUC": auc_prev, "AUC_grey": gauc_prev}, "oof_new": {"AUC": auc_new, "AUC_grey": gauc_new}},
           "threshold": threshold, "operating_points": OPERATING_POINTS, "sensitivity_target": SENS_TARGET, "oof_operating_point": op,
           "baseline": {"C": best_c, "oof_auc": best_auc, "threshold": base_threshold},
           "oof_comparison": cmp.to_dict(orient="records"), "regression_comparison": reg_cmp.to_dict(orient="records"),
           "runtime_s": time.time() - t_start}
(REP / "training_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

md = ["# Training report (training set only, 5-fold cross-validation)\n",
      f"- Training set: {len(train)} adults, {y.sum()} with advanced fibrosis (LSM ≥ 9.7 kPa, {y.mean():.1%})",
      f"- MICE imputation fitted inside each fold; {len(FEATURES)} candidate predictors",
      f"- Feature selection by mean |SHAP| (classifier + regressor): kept **{K}** — " + ", ".join(SELECTED),
      "- CV AUC by number of features: " + ", ".join(f"k={k}: {v:.4f}" for k, v in curve.items()),
      f"- Random search: XGBoost classifier CV AUC {clf_cv:.4f}; XGBoost regressor (L2) CV R² {reg_cv:.4f}",
      f"- Optuna (TPE, LIV_FIB#2 approach): XGBoost CV AUC {xgb_opt_cv:.4f}, LightGBM {lgb_cv:.4f}, CatBoost {cat_cv:.4f}, "
      f"L1 regressor CV R² {reg_l1_cv:.4f}",
      f"- Logistic regression (all {len(FEATURES)} predictors, Yeo-Johnson scaled): C = {best_c}, OOF AUC {best_auc:.4f}",
      f"- Design check (not worse on overall AND grey-zone OOF AUC): previous {auc_prev:.4f} / {gauc_prev:.4f}, "
      f"five-component {auc_new:.4f} / {gauc_new:.4f} → **{FINAL_NAME}**",
      f"- Final risk = sigmoid({RECAL[0]:.3f} + {RECAL[1]:.3f} × blend), blend = equal-weight mean of the components' log-odds "
      f"(regressor mapped to log-odds by {cal_a:.3f} + {cal_b:.3f} × prediction)",
      f"- Primary triage threshold: risk ≥ **{threshold:.4f}** (≥ {SENS_TARGET:.0%} sensitivity on out-of-fold predictions)\n",
      "## Out-of-fold comparison (training data)\n", to_markdown(cmp, 4),
      "\n## Operating points (out-of-fold, training data)\n", to_markdown(op_rows, 4),
      "\n## Tracking tool: regressor comparison (out-of-fold, training data)\n", to_markdown(reg_cmp, 4),
      f"\nRuntime: {time.time()-t_start:.0f} s on {N_THREADS} CPU threads."]
(REP / "training_report.md").write_text("\n".join(md), encoding="utf-8")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ax = axes[0]
ks = list(curve)
ax.plot(range(len(ks)), [curve[k] for k in ks], color=BLUE, lw=2, marker="o", ms=7, mec=SURF, mew=1.5)
ax.plot([ks.index(K)], [curve[K]], "o", color=ORANGE, ms=11, mec=SURF, mew=2, zorder=5)
ax.annotate(f"chosen: top {K}", (ks.index(K), curve[K]), xytext=(0, -22), textcoords="offset points", ha="center", color=INK2, fontsize=9)
ax.set_xticks(range(len(ks))); ax.set_xticklabels([str(k) for k in ks])
ax.set(title="Feature selection (training CV)", xlabel="Number of top-SHAP features", ylabel="CV ROC-AUC (blend)")
ax = axes[1]
top = ranking.head(20)[::-1]
ax.barh(top.index, top.values, color=[BLUE if f in SELECTED else GRID for f in top.index], height=0.65)
ax.set(title="Feature ranking: mean |SHAP| share (top 20)", xlabel="Share of total |SHAP| (classifier + regressor)")
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", labelsize=9)
fig.tight_layout(); fig.savefig(FIG / "20_feature_selection.png", dpi=130); plt.close(fig)

print(f"\nSaved models/ and reports/ (total {time.time()-t_start:.0f}s)")
