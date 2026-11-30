"""
04_evaluate.py - Evaluate the trained Silent Liver ML Model ONCE on the held-out test set.

    A. Triage tool   (advanced fibrosis, LSM >= 9.7 kPa): sensitivity first, vs FIB-4 / APRI / logistic baseline
    B. Grey-zone test: test patients with FIB-4 1.30-2.67, whom FIB-4 cannot classify
    C. Tracking tool (liver stiffness in kPa)
    D. SHAP explanations (global + individual patients)
    E. Fairness audit by sex, race/ethnicity, age group and survey cycle

Nothing here is fitted or tuned: the model, threshold and baseline all come from 03_train.py.
Outputs: reports/results.md, reports/test_metrics.json, reports/test_predictions.csv,
         reports/subgroups.csv, reports/figures/3x_*.png
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error, precision_recall_curve,
                             r2_score, roc_auc_score, roc_curve)

from liver_utils import FIB4_HIGH, FIB4_LOW, LSM_ADVANCED, RANDOM_STATE, binary_metrics, to_markdown

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA, REP, FIG, MOD = ROOT / "data" / "processed", ROOT / "reports", ROOT / "reports" / "figures", ROOT / "models"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": MUTED,
                     "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "legend.frameon": False,
                     "legend.labelcolor": INK2})

test = pd.read_csv(DATA / "test.csv")
model = joblib.load(MOD / "silent_liver_model.joblib")
base = joblib.load(MOD / "baseline_logistic.joblib")

y = test["ADVANCED_FIBROSIS"].values
risk = model.predict_risk(test)
flag = risk >= model.threshold
lsm_pred = model.predict_lsm(test)
base_p = base["model"].predict_proba(pd.DataFrame(base["imputer"].transform(test[base["features"]]), columns=base["features"]))[:, 1]
base_flag = base_p >= base["threshold"]
fib4, apri = test["FIB4"].values, test["APRI"].values
zone = test["FIB4_ZONE"].values
grey = zone == "grey"
fib4_flag = np.where(np.isnan(fib4), False, fib4 >= FIB4_LOW)       # "not low risk" -> needs further work-up
fib4_high = np.where(np.isnan(fib4), False, fib4 > FIB4_HIGH)       # FIB-4 rule-in
rng = np.random.default_rng(RANDOM_STATE)
BOOT = [rng.integers(0, len(test), len(test)) for _ in range(1000)]


def ci(fn, mask=None):
    """95 % bootstrap CI of fn(idx) over resamples of the test set (optionally within a subset)."""
    vals = []
    for b in BOOT:
        idx = b if mask is None else rng.choice(np.flatnonzero(mask), mask.sum(), replace=True)
        try:
            vals.append(fn(idx))
        except ValueError:
            pass
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def auc_safe(yy, ss):
    ok = ~np.isnan(ss)
    return roc_auc_score(yy[ok], ss[ok])


def fmt_ci(v, c, pct=True):
    return f"{v:.1%} ({c[0]:.1%}–{c[1]:.1%})" if pct else f"{v:.3f} ({c[0]:.3f}–{c[1]:.3f})"


M = {}
# ============================================================================ A. triage tool
sens = lambda idx, f: f[idx][y[idx] == 1].mean()
spec = lambda idx, f: 1 - f[idx][y[idx] == 0].mean()
M["triage"] = {**binary_metrics(y, flag), "AUC": roc_auc_score(y, risk), "PR_AUC": average_precision_score(y, risk),
               "AUC_CI": ci(lambda i: roc_auc_score(y[i], risk[i])), "Sensitivity_CI": ci(lambda i: sens(i, flag)),
               "Specificity_CI": ci(lambda i: spec(i, flag)), "Threshold": model.threshold, "n": int(len(y)), "cases": int(y.sum()),
               "Prevalence": float(y.mean()), "Brier": brier_score_loss(y, risk)}
MODEL_NAME = "Silent Liver model (" + " + ".join(list(model.clfs) + ["regressor"] + (["logistic"] if model.lin is not None else [])) + ")"
comparators = {
    MODEL_NAME: (risk, flag),
    "Logistic regression alone (baseline)": (base_p, base_flag),
    "FIB-4 ≥ 1.30 (standard rule-out cut)": (fib4, fib4_flag),
    "FIB-4 > 2.67 (standard rule-in cut)": (fib4, fib4_high),
}
rows = []
for name, (score, f) in comparators.items():
    r = binary_metrics(y, f)
    rows.append({"method": name, "AUC": auc_safe(y, score), "PR_AUC": average_precision_score(y[~np.isnan(score)], score[~np.isnan(score)]),
                 "Sensitivity": r["Sensitivity"], "Specificity": r["Specificity"], "PPV": r["PPV"], "NPV": r["NPV"],
                 "Flagged": r["Flagged_share"], "Cases_missed": r["FN"]})
rows.append({"method": "APRI (continuous score)", "AUC": auc_safe(y, apri), "PR_AUC": average_precision_score(y[~np.isnan(apri)], apri[~np.isnan(apri)]),
             "Sensitivity": np.nan, "Specificity": np.nan, "PPV": np.nan, "NPV": np.nan, "Flagged": np.nan, "Cases_missed": np.nan})
comp = pd.DataFrame(rows)
M["auc_difference_model_minus_fib4_CI"] = ci(lambda i: roc_auc_score(y[i], risk[i]) - auc_safe(y[i], fib4[i]))

# all operating points were fixed on training out-of-fold predictions (03_train.py); reported here, none chosen here
op_rows = []
for name, cut in model.operating_points.items():
    for scope, m in [("all patients", np.ones(len(y), bool)), ("grey zone", grey)]:
        r = binary_metrics(y[m], risk[m] >= cut)
        op_rows.append({"operating point": name, "cut-off": cut, "patients": scope, **{k: r[k] for k in
                        ("Sensitivity", "Specificity", "PPV", "NPV", "Accuracy", "F1", "Flagged_share")}, "Missed": r["FN"]})
ops = pd.DataFrame(op_rows)
M["operating_points"] = ops.to_dict(orient="records")

# ============================================================================ B. grey-zone test
g_y, g_r, g_f = y[grey], risk[grey], flag[grey]
M["grey_zone"] = {**binary_metrics(g_y, g_f), "n": int(grey.sum()), "cases": int(g_y.sum()), "share_of_test": float(grey.mean()),
                  "AUC_model": roc_auc_score(g_y, g_r), "AUC_model_CI": ci(lambda i: roc_auc_score(y[i], risk[i]), grey),
                  "AUC_FIB4": roc_auc_score(g_y, fib4[grey]), "AUC_FIB4_CI": ci(lambda i: roc_auc_score(y[i], fib4[i]), grey),
                  "AUC_baseline": roc_auc_score(g_y, base_p[grey]),
                  "Sensitivity_CI": ci(lambda i: sens(i, flag), grey), "Specificity_CI": ci(lambda i: spec(i, flag), grey),
                  "NPV_CI": ci(lambda i: 1 - y[i][~flag[i]].mean(), grey)}
reclass = pd.crosstab(pd.Series(np.where(g_f, "High-risk tier", "Low-risk tier"), name="Model tier"),
                      pd.Series(np.where(g_y == 1, "Advanced fibrosis", "No advanced fibrosis"), name="FibroScan truth"))
# pathway: FIB-4 first, model only for the grey zone (low -> low, high -> high, grey -> model)
pathway_flag = np.where(zone == "high", True, np.where(zone == "grey", flag, np.where(zone == "low", False, flag)))
M["pathway_fib4_then_model"] = binary_metrics(y, pathway_flag)
M["fib4_low_zone"] = {"n": int((zone == "low").sum()), "cases": int(y[zone == "low"].sum()),
                      "cases_flagged_by_model": int((flag & (zone == "low") & (y == 1)).sum())}

# ============================================================================ C. tracking tool (regression)
lsm = test["LSM_KPA"].values
M["tracking"] = {"R2_log": r2_score(np.log(lsm), np.log(lsm_pred)), "R2_kPa": r2_score(lsm, lsm_pred),
                 "MAE_kPa": mean_absolute_error(lsm, lsm_pred), "MedianAE_kPa": float(np.median(np.abs(lsm - lsm_pred))),
                 "Spearman": spearmanr(lsm, lsm_pred)[0], "AUC_pred_LSM_for_advanced": roc_auc_score(y, lsm_pred),
                 "MAE_kPa_CI": ci(lambda i: mean_absolute_error(lsm[i], lsm_pred[i])),
                 "R2_log_CI": ci(lambda i: r2_score(np.log(lsm[i]), np.log(lsm_pred[i]))),
                 "Within_2kPa": float((np.abs(lsm - lsm_pred) <= 2).mean()),
                 "Within_2kPa_grey": float((np.abs(lsm - lsm_pred)[grey] <= 2).mean()),
                 "MedianAE_grey": float(np.median(np.abs(lsm - lsm_pred)[grey])),
                 "MAE_grey": float(np.abs(lsm - lsm_pred)[grey].mean())}
bands = pd.cut(lsm, [0, 5, 7, 9.7, 15, 100], labels=["<5", "5–7", "7–9.7", "9.7–15", "≥15"], right=False)
band_tab = pd.DataFrame({"actual": lsm, "pred": lsm_pred, "band": bands}).groupby("band", observed=True).agg(
    n=("actual", "size"), mean_actual=("actual", "mean"), mean_predicted=("pred", "mean"),
    MAE=("actual", lambda s: np.abs(s - lsm_pred[s.index]).mean())).reset_index()

# ============================================================================ E. fairness audit
sub = test[["MALE", "AGE", "RACE_ETH", "CYCLE"]].copy()
sub["SEX"] = sub["MALE"].map({1: "Male", 0: "Female"})
sub["AGE_GRP"] = pd.cut(sub["AGE"], [18, 40, 60, 81], labels=["18-39", "40-59", "60-80"], right=False).astype(str)
sg_rows = []
for gcol in ["SEX", "RACE_ETH", "AGE_GRP", "CYCLE"]:
    for lvl in sorted(sub[gcol].unique()):
        m = (sub[gcol] == lvl).values
        r = binary_metrics(y[m], flag[m])
        sg_rows.append({"group": gcol, "level": lvl, "n": int(m.sum()), "cases": int(y[m].sum()),
                        "AUC": roc_auc_score(y[m], risk[m]) if 0 < y[m].sum() < m.sum() else np.nan,
                        "Sensitivity": r["Sensitivity"], "Specificity": r["Specificity"], "Flagged": r["Flagged_share"],
                        "MAE_kPa": mean_absolute_error(lsm[m], lsm_pred[m])})
sg = pd.DataFrame(sg_rows)
sg.to_csv(REP / "subgroups.csv", index=False)

# ============================================================================ D. SHAP
risk_expl, lsm_expl = model.explain(test)

# ============================================================================ figures
# 30 - triage
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
ax = axes[0]
for name, score, col, lw in [("Silent Liver model", risk, BLUE, 2.6), ("Logistic baseline", base_p, AQUA, 1.4),
                             ("FIB-4", fib4, ORANGE, 1.8), ("APRI", apri, YELLOW, 1.4)]:
    ok = ~np.isnan(score)
    fpr, tpr, _ = roc_curve(y[ok], score[ok])
    ax.plot(fpr, tpr, color=col, lw=lw, label=f"{name} (AUC {roc_auc_score(y[ok], score[ok]):.3f})")
r_ = binary_metrics(y, flag); f_ = binary_metrics(y, fib4_flag)
ax.plot(1 - r_["Specificity"], r_["Sensitivity"], "o", color=BLUE, ms=10, mec=SURF, mew=2, zorder=5)
ax.plot(1 - f_["Specificity"], f_["Sensitivity"], "s", color=ORANGE, ms=9, mec=SURF, mew=2, zorder=5)
ax.annotate("model threshold", (1 - r_["Specificity"], r_["Sensitivity"]), xytext=(10, -4), textcoords="offset points", fontsize=8, color=INK2)
ax.annotate("FIB-4 ≥ 1.30", (1 - f_["Specificity"], f_["Sensitivity"]), xytext=(10, -4), textcoords="offset points", fontsize=8, color=INK2)
ax.plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1)
ax.set(title="ROC: advanced fibrosis (test set)", xlabel="False positive rate", ylabel="Sensitivity"); ax.legend(loc="lower right", fontsize=8.5)
ax = axes[1]
for name, score, col in [("Silent Liver model", risk, BLUE), ("FIB-4", fib4, ORANGE)]:
    ok = ~np.isnan(score)
    pr, rc, _ = precision_recall_curve(y[ok], score[ok])
    ax.plot(rc, pr, color=col, lw=2, label=f"{name} (PR-AUC {average_precision_score(y[ok], score[ok]):.3f})")
ax.axhline(y.mean(), color=AXIS, ls="--", lw=1); ax.text(0.02, y.mean() + 0.012, f"prevalence {y.mean():.1%} (no-skill line)", ha="left", fontsize=8, color=MUTED)
ax.set(title="Precision–recall (test set)", xlabel="Sensitivity (recall)", ylabel="PPV (precision)"); ax.legend(fontsize=8.5)
ax = axes[2]
cm = np.array([[r_["TN"], r_["FP"]], [r_["FN"], r_["TP"]]])
ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#f0f6fe", "#86b6ef", "#1c5cab"]))
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center", fontsize=12, color="white" if cm[i, j] > cm.max() * 0.6 else INK)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.grid(False)
ax.set_xticklabels(["Low-risk tier", "High-risk tier"]); ax.set_yticklabels(["No advanced\nfibrosis", "Advanced\nfibrosis"])
ax.set_title(f"Triage tiers (threshold {model.threshold:.3f})")
fig.tight_layout(); fig.savefig(FIG / "30_triage_tool.png", dpi=130); plt.close(fig)

# 31 - grey zone
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
ax = axes[0]
for name, score, col, lw in [("Silent Liver model", g_r, BLUE, 2.6), ("FIB-4", fib4[grey], ORANGE, 1.8)]:
    fpr, tpr, _ = roc_curve(g_y, score)
    ax.plot(fpr, tpr, color=col, lw=lw, label=f"{name} (AUC {roc_auc_score(g_y, score):.3f})")
ax.plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1)
ax.set(title=f"Grey-zone patients only (FIB-4 1.30–2.67, n={grey.sum()})", xlabel="False positive rate", ylabel="Sensitivity")
ax.legend(loc="lower right", fontsize=9)
ax = axes[1]
tiers = ["Low-risk tier", "High-risk tier"]
neg = [reclass.loc[t, "No advanced fibrosis"] if t in reclass.index else 0 for t in tiers]
pos = [reclass.loc[t, "Advanced fibrosis"] if t in reclass.index else 0 for t in tiers]
ax.bar(tiers, neg, color=BLUE, width=0.55, label="No advanced fibrosis")
ax.bar(tiers, pos, bottom=neg, color=ORANGE, width=0.55, label="Advanced fibrosis (FibroScan)")
for i in range(2):
    ax.text(i, neg[i] + pos[i] + 5, f"{neg[i] + pos[i]} patients\n{pos[i]} with advanced fibrosis", ha="center", va="bottom", fontsize=9, color=INK2)
ax.set(title="Model reclassifies every grey-zone patient", ylabel="Grey-zone test patients", ylim=(0, max(n + p for n, p in zip(neg, pos)) * 1.25))
ax.grid(axis="x", visible=False); ax.legend(loc="upper right", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "31_grey_zone_test.png", dpi=130); plt.close(fig)

# 32 - tracking tool
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
ax = axes[0]
ax.scatter(lsm, lsm_pred, s=9, color=BLUE, alpha=0.35, edgecolors="none")
ax.plot([1.5, 75], [1.5, 75], color=AXIS, ls="--", lw=1)
ax.axvline(LSM_ADVANCED, color=MUTED, ls=":", lw=1); ax.axhline(LSM_ADVANCED, color=MUTED, ls=":", lw=1)
ax.set_xscale("log"); ax.set_yscale("log")
for a in (ax.xaxis, ax.yaxis):
    a.set_major_formatter(matplotlib.ticker.ScalarFormatter()); a.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xticks([2, 5, 9.7, 20, 50]); ax.set_yticks([2, 5, 9.7, 20])
ax.set(title=f"Tracking tool: predicted vs measured stiffness (R² log {M['tracking']['R2_log']:.2f})", xlabel="Measured LSM (kPa)", ylabel="Predicted LSM (kPa)")
ax = axes[1]
x = np.arange(len(band_tab)); w = 0.38
ax.bar(x - w / 2, band_tab["mean_actual"], w, color=MUTED, label="Measured (mean)")
ax.bar(x + w / 2, band_tab["mean_predicted"], w, color=BLUE, label="Predicted (mean)")
ax.set_xticks(x); ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(band_tab["band"], band_tab["n"])])
ax.set(title="Mean stiffness by measured band (kPa)", ylabel="kPa"); ax.grid(axis="x", visible=False); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "32_tracking_tool.png", dpi=130); plt.close(fig)

# 33 - SHAP global (triage risk) ; 34 - SHAP global (tracking)
for expl, name, title in [(risk_expl, "33_shap_triage_global.png", "SHAP: what drives the advanced-fibrosis risk (log-odds)"),
                          (lsm_expl, "34_shap_tracking_global.png", "SHAP: what drives predicted liver stiffness (log kPa)")]:
    plt.figure()
    shap.plots.beeswarm(expl, max_display=15, show=False, plot_size=(10, 7))
    plt.title(title, loc="left", fontsize=12, fontweight="bold", color=INK)
    plt.tight_layout(); plt.savefig(FIG / name, dpi=130); plt.close("all")

# 35 - SHAP for two grey-zone patients (chosen by predicted risk only: highest and lowest in the grey zone)
gi = np.flatnonzero(grey)
examples = {"highest": gi[np.argmax(risk[gi])], "lowest": gi[np.argmin(risk[gi])]}
for tag, i in examples.items():
    plt.figure()
    shap.plots.waterfall(risk_expl[i], max_display=12, show=False)
    fig = plt.gcf(); fig.set_size_inches(10, 7.5)
    truth = "advanced fibrosis" if y[i] else "no advanced fibrosis"
    fig.suptitle(f"Grey-zone patient with the {tag} model risk\n"
                 f"FIB-4 {fib4[i]:.2f} (indeterminate) → model risk {risk[i]:.1%} → {'HIGH' if flag[i] else 'LOW'}-risk tier\n"
                 f"FibroScan truth: LSM {lsm[i]:.1f} kPa ({truth}).  Bars = SHAP contribution in log-odds",
                 x=0.02, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(FIG / f"35_shap_patient_{tag}_risk.png", dpi=130); plt.close("all")

# 36 - fairness
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
colors = {"SEX": BLUE, "RACE_ETH": ORANGE, "AGE_GRP": AQUA, "CYCLE": YELLOW}
for ax, col, overall in [(axes[0], "AUC", M["triage"]["AUC"]), (axes[1], "Sensitivity", M["triage"]["Sensitivity"])]:
    ax.barh(range(len(sg)), sg[col], color=[colors[g] for g in sg["group"]], height=0.65)
    ax.axvline(overall, color=INK, ls="--", lw=1)
    for i, (v, n, c) in enumerate(zip(sg[col], sg["n"], sg["cases"])):
        ax.text(v + 0.005, i, f"{v:.2f}  (n={n}, cases={c})", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(sg))); ax.set_yticklabels(sg["level"], fontsize=9); ax.invert_yaxis()
    ax.set(title=f"Test {col} by subgroup (dashed = overall {overall:.2f})", xlim=(0.4, 1.12)); ax.grid(axis="y", visible=False)
handles = [matplotlib.patches.Patch(color=c, label=l) for l, c in zip(["Sex", "Race/ethnicity", "Age", "Cycle"], colors.values())]
axes[1].legend(handles=handles, loc="lower right", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "36_fairness_audit.png", dpi=130); plt.close(fig)

# 37 - calibration
fig, ax = plt.subplots(figsize=(6.5, 5.2))
frac, mean_p = calibration_curve(y, risk, n_bins=10, strategy="quantile")
ax.plot([0, max(mean_p.max(), frac.max())], [0, max(mean_p.max(), frac.max())], color=AXIS, ls="--", lw=1)
ax.plot(mean_p, frac, color=BLUE, lw=2, marker="o", ms=6, mec=SURF, mew=1.5)
ax.set(title="Calibration of the risk score (test set)", xlabel="Predicted risk", ylabel="Observed share with advanced fibrosis")
fig.tight_layout(); fig.savefig(FIG / "37_calibration.png", dpi=130); plt.close(fig)

# ============================================================================ outputs
pd.DataFrame({"SEQN": test["SEQN"], "FIB4": fib4, "FIB4_ZONE": zone, "risk": risk, "tier": np.where(flag, "high risk", "low risk"),
              "true_advanced_fibrosis": y, "LSM_measured_kPa": lsm, "LSM_predicted_kPa": lsm_pred}).to_csv(REP / "test_predictions.csv", index=False)
(REP / "test_metrics.json").write_text(json.dumps(M, indent=2, default=float), encoding="utf-8")

T, G, P, R = M["triage"], M["grey_zone"], M["pathway_fib4_then_model"], M["tracking"]
fp = binary_metrics(y, fib4_flag)
mean_abs = pd.Series(np.abs(risk_expl.values).mean(axis=0), index=risk_expl.feature_names).sort_values(ascending=False)
md = ["# Test-set results (held-out 20 %)\n",
      "The test set has been scored three times in total: (1) the XGBoost-only blend, (2) after a training-only rule added "
      "logistic regression, (3) this final version, after a training-only experiment adopted the LIV_FIB#2-style "
      "five-component blend and L1 tracking regressor. Every design choice was made on training data; no test result was "
      "used to choose between versions.\n",
      f"Test set: {T['n']} adults, {T['cases']} with advanced fibrosis (LSM ≥ {LSM_ADVANCED} kPa, {T['Prevalence']:.1%}). "
      "All thresholds and model settings were fixed on the training set before this evaluation.\n",
      "## A. Triage tool (classification)\n",
      f"- ROC-AUC **{fmt_ci(T['AUC'], T['AUC_CI'], False)}**, PR-AUC {T['PR_AUC']:.3f} (prevalence {T['Prevalence']:.3f})",
      f"- At the pre-set threshold (risk ≥ {T['Threshold']:.3f}, chosen for ≥ 80 % sensitivity on training data): "
      f"**sensitivity {fmt_ci(T['Sensitivity'], T['Sensitivity_CI'])}**, specificity {fmt_ci(T['Specificity'], T['Specificity_CI'])}, "
      f"NPV {T['NPV']:.1%}, PPV {T['PPV']:.1%}, accuracy {T['Accuracy']:.1%}, flagged {T['Flagged_share']:.1%} of people; "
      f"Brier score {T['Brier']:.4f}",
      f"- FIB-4 ≥ 1.30 on the same people: sensitivity {fp['Sensitivity']:.1%}, specificity {fp['Specificity']:.1%}, flagged {fp['Flagged_share']:.1%}",
      f"- AUC gain over FIB-4: {T['AUC'] - auc_safe(y, fib4):+.3f} (95 % CI {M['auc_difference_model_minus_fib4_CI'][0]:+.3f} to {M['auc_difference_model_minus_fib4_CI'][1]:+.3f})",
      f"- Of the {M['fib4_low_zone']['cases']} advanced-fibrosis cases that FIB-4 labels **low risk**, the model flags {M['fib4_low_zone']['cases_flagged_by_model']}.\n",
      to_markdown(comp, 3),
      "\n### Operating points (cut-offs fixed on training data)\n",
      to_markdown(ops, 3),
      "\n## B. Grey-zone test (FIB-4 1.30–2.67)\n",
      f"- {G['n']} test patients ({G['share_of_test']:.1%}) are in the FIB-4 grey zone; {G['cases']} have advanced fibrosis.",
      f"- FIB-4 cannot classify any of them. Its ranking inside the zone: AUC {fmt_ci(G['AUC_FIB4'], G['AUC_FIB4_CI'], False)}.",
      f"- The model ranks them with AUC **{fmt_ci(G['AUC_model'], G['AUC_model_CI'], False)}** (logistic baseline {G['AUC_baseline']:.3f}).",
      f"- It places **every** grey-zone patient in a clear tier: {G['Flagged_share']:.1%} high-risk, {1 - G['Flagged_share']:.1%} low-risk.",
      f"- Sensitivity {fmt_ci(G['Sensitivity'], G['Sensitivity_CI'])}, specificity {fmt_ci(G['Specificity'], G['Specificity_CI'])}, "
      f"**NPV {fmt_ci(G['NPV'], G['NPV_CI'])}**, PPV {G['PPV']:.1%}, accuracy {G['Accuracy']:.1%}.\n",
      to_markdown(reclass.reset_index(), 0),
      f"\nPathway *FIB-4 first, model for the grey zone*: sensitivity {P['Sensitivity']:.1%}, specificity {P['Specificity']:.1%}, flagged {P['Flagged_share']:.1%} "
      f"(model for everyone: sensitivity {T['Sensitivity']:.1%}, specificity {T['Specificity']:.1%}).\n",
      "## C. Tracking tool (regression)\n",
      f"- R² on log scale **{fmt_ci(R['R2_log'], R['R2_log_CI'], False)}**, MAE {R['MAE_kPa']:.2f} kPa (95 % CI {R['MAE_kPa_CI'][0]:.2f}–{R['MAE_kPa_CI'][1]:.2f}), "
      f"median absolute error {R['MedianAE_kPa']:.2f} kPa, Spearman ρ {R['Spearman']:.2f}",
      f"- Within ±2 kPa of the FibroScan value: **{R['Within_2kPa']:.1%}** of all patients, {R['Within_2kPa_grey']:.1%} of grey-zone patients "
      f"(grey-zone median error {R['MedianAE_grey']:.2f} kPa, MAE {R['MAE_grey']:.2f} kPa)",
      f"- Predicted stiffness alone separates advanced fibrosis with AUC {R['AUC_pred_LSM_for_advanced']:.3f}\n",
      to_markdown(band_tab, 2),
      "\n## D. SHAP explanations\n",
      "Top drivers of the triage risk (mean |SHAP|, log-odds): " + ", ".join(f"{k} {v:.3f}" for k, v in mean_abs.head(10).items()),
      "\nFigures: 33 (global triage), 34 (global tracking), 35 (two grey-zone patients).\n",
      "## E. Fairness audit\n", to_markdown(sg, 3)]
(REP / "results.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
