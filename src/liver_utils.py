"""
Shared code for the Silent Liver ML Model (kept in a module so the saved model can be loaded from any script).

The saved model (models/silent_liver_model.joblib) is one SilentLiverModel object:

    raw routine data --MICE--> all predictors --+--> selected features --+--> XGBoost / CatBoost / LightGBM classifiers (log-odds)
                                                |                        +--> XGBoost regressor, squared error (log kPa -> log-odds)
                                                |                        +--> XGBoost regressor, L1/median loss  = "tracking tool" (kPa)
                                                +--> logistic regression (log-odds, all predictors)
    blend      = equal-weight mean of the triage components' log-odds
    risk logit = r0 + r1 * blend          (2-parameter recalibration fitted on training out-of-fold predictions)

Every component is additive in log-odds, so SHAP values stay exact:
    SHAP_risk = r1/K * (sum of TreeSHAP of the classifiers + b * TreeSHAP_regressor + coef * Yeo-Johnson-scaled value)
(the logistic model is additive per feature and its scaled training features have mean 0, so coef * value is its exact SHAP value).
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

# ----------------------------------------------------------------------------- shared definitions
LSM_ADVANCED = 9.7            # kPa, advanced fibrosis (>= F3), Eddowes et al. 2019
FIB4_LOW, FIB4_HIGH = 1.30, 2.67
TARGETS = ["LSM_KPA", "LOG_LSM", "ADVANCED_FIBROSIS"]
AUDIT = ["SEQN", "CYCLE", "RACE_ETH", "INCOME_PIR", "FIB4_ZONE"]   # never used as model inputs
RANDOM_STATE = 42


def feature_columns(df):
    return [c for c in df.columns if c not in TARGETS + AUDIT]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def tree_margin(model, X):
    """Raw log-odds output of a fitted XGBoost / CatBoost / LightGBM classifier."""
    if isinstance(model, CatBoostClassifier):
        return model.predict(X, prediction_type="RawFormulaVal")
    if isinstance(model, LGBMClassifier):
        return model.predict(X, raw_score=True)
    return model.predict(X, output_margin=True)


def _tree_shap(model, X):
    """TreeSHAP values and base values in the model's raw output space (log-odds or log kPa)."""
    import shap
    e = shap.TreeExplainer(model)(X)
    values, base = e.values, np.asarray(e.base_values, dtype=float)
    if values.ndim == 3:                       # some binary classifiers return one slice per class
        values = values[:, :, 1]
        base = base[:, 1] if base.ndim == 2 else base
    return values, np.broadcast_to(base, (len(X),)).astype(float)


# ----------------------------------------------------------------------------- the model
class SilentLiverModel:
    def __init__(self, imputer, input_features, features, clfs, reg, cal_a, cal_b, lin, reg_track, recal, threshold,
                 operating_points):
        self.imputer = imputer                # MICE (IterativeImputer) fitted on the training set only
        self.input_features = input_features  # all predictor columns the imputer expects
        self.features = features              # columns used by the tree models
        self.clfs = clfs                      # {"XGBoost": ..., "CatBoost": ..., "LightGBM": ...} tree classifiers
        self.reg = reg                        # XGBoost regressor (squared error, log kPa) - triage component
        self.cal_a, self.cal_b = cal_a, cal_b  # regressor output -> log-odds (fitted on training OOF predictions)
        self.lin = lin                        # Pipeline(PowerTransformer, LogisticRegression) on all predictors, or None
        self.reg_track = reg_track            # XGBoost regressor (L1 / median loss, log kPa) - the tracking tool
        self.recal = recal                    # (r0, r1): final risk logit = r0 + r1 * blend
        self.threshold = threshold            # primary triage cut-off (>= 80 % sensitivity on training OOF)
        self.operating_points = operating_points  # {name: probability cut-off}, all fixed on training OOF

    @property
    def n_components(self):
        return len(self.clfs) + 1 + (self.lin is not None)

    def impute(self, df):
        return pd.DataFrame(self.imputer.transform(df[self.input_features]), columns=self.input_features, index=df.index)

    def transform(self, df):
        return self.impute(df)[self.features]

    def blend(self, X_full):
        X = X_full[self.features]
        parts = [tree_margin(m, X) for m in self.clfs.values()]
        parts.append(self.cal_a + self.cal_b * self.reg.predict(X))
        if self.lin is not None:
            parts.append(self.lin.decision_function(X_full))
        return np.mean(parts, axis=0)

    def risk_logit(self, df=None, X_full=None):
        X_full = self.impute(df) if X_full is None else X_full
        return self.recal[0] + self.recal[1] * self.blend(X_full)

    def predict_risk(self, df):
        """Probability of advanced fibrosis (LSM >= 9.7 kPa)."""
        return sigmoid(self.risk_logit(df))

    def predict_tier(self, df, operating_point=None):
        """Triage tool: 'high risk' / 'low risk' (primary cut-off unless another named operating point is given)."""
        cut = self.threshold if operating_point is None else self.operating_points[operating_point]
        return np.where(self.predict_risk(df) >= cut, "high risk", "low risk")

    def predict_lsm(self, df):
        """Tracking tool: estimated liver stiffness in kPa (median-loss regressor)."""
        return np.exp(self.reg_track.predict(self.transform(df)))

    def explain(self, df):
        """SHAP explanations. Returns (risk explanation in log-odds, stiffness explanation in log kPa)."""
        import shap
        X_full = self.impute(df)
        X = X_full[self.features]
        k, r1 = self.n_components, self.recal[1]
        cols = [self.input_features.index(f) for f in self.features]
        values = np.zeros((len(X_full), len(self.input_features)))
        base = np.zeros(len(X_full))
        for m in self.clfs.values():
            v, b0 = _tree_shap(m, X)
            values[:, cols] += v
            base += b0
        v, b0 = _tree_shap(self.reg, X)
        values[:, cols] += self.cal_b * v
        base += self.cal_a + self.cal_b * b0
        if self.lin is not None:
            values += self.lin[-1].coef_[0] * self.lin[0].transform(X_full)   # Yeo-Johnson + standardise (mean 0 on training data)
            base += self.lin[-1].intercept_[0]
        values, base = values * r1 / k, self.recal[0] + base * r1 / k
        risk = shap.Explanation(values=values, base_values=base, data=X_full.values, feature_names=list(self.input_features))
        assert np.allclose(base + values.sum(axis=1), self.risk_logit(X_full=X_full), atol=1e-3), "SHAP values not additive"
        return risk, shap.TreeExplainer(self.reg_track)(X)


# ----------------------------------------------------------------------------- small helpers
def to_markdown(df: pd.DataFrame, digits=3) -> str:
    """Minimal DataFrame -> GitHub markdown table (avoids the optional 'tabulate' dependency)."""
    fmt = lambda v: f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def binary_metrics(y, flag):
    y, flag = np.asarray(y).astype(bool), np.asarray(flag).astype(bool)
    tp, fn = (flag & y).sum(), (~flag & y).sum()
    tn, fp = (~flag & ~y).sum(), (flag & ~y).sum()
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {"Sensitivity": sens, "Specificity": spec, "PPV": tp / max(tp + fp, 1), "NPV": tn / max(tn + fn, 1),
            "Balanced_accuracy": (sens + spec) / 2, "Accuracy": (tp + tn) / len(y),
            "F1": 2 * tp / max(2 * tp + fp + fn, 1), "Flagged_share": flag.mean(), "TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp)}
