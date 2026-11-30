"""
02_eda.py - Exploratory data analysis for the Silent Liver ML Model.

Everything that could influence modelling choices is computed on the TRAINING set only.
The test set appears only in the train-vs-test balance check (features only).

Outputs: reports/figures/0x_*.png, reports/eda_summary.md, reports/table1_advanced_fibrosis.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from liver_utils import FIB4_HIGH, FIB4_LOW, LSM_ADVANCED, feature_columns

ROOT = Path(__file__).resolve().parents[1]
DATA, REP, FIG = ROOT / "data" / "processed", ROOT / "reports", ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#184f95", "#3987e5", "#f0efec", "#e66767", "#a32c2c"])
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": MUTED,
                     "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "legend.frameon": False,
                     "legend.labelcolor": INK2, "font.size": 10})

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
FEATURES = feature_columns(train)
y = train["ADVANCED_FIBROSIS"]
md = [f"# EDA summary (training set, n = {len(train)})\n"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)


def pct_axis(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


# ----------------------------------------------------------------------------- 01 target
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
ax = axes[0]
bins = np.logspace(np.log10(1.5), np.log10(75), 60)
ax.hist(train["LSM_KPA"], bins=bins, color=BLUE, edgecolor=SURF, linewidth=0.5)
ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xticks([2, 5, 9.7, 20, 50, 75]); ax.set_xticklabels(["2", "5", "9.7", "20", "50", "75"])
ax.axvline(LSM_ADVANCED, color=INK, lw=1.2, ls="--")
ax.text(LSM_ADVANCED * 1.06, ax.get_ylim()[1] * 0.95, "9.7 kPa\nadvanced fibrosis (≥ F3)", color=INK2, fontsize=9, va="top",
        bbox=dict(facecolor=SURF, edgecolor="none", pad=1.5))
ax.set(title="Liver stiffness (FibroScan), log scale", xlabel="LSM (kPa)", ylabel="Participants")
ax = axes[1]
ax.barh(["Advanced fibrosis"], [1], color=GRID, height=0.45)
ax.barh(["Advanced fibrosis"], [y.mean()], color=ORANGE, height=0.45)
ax.text(y.mean() + 0.01, 0, f"{y.mean():.1%} positive ({y.sum()} of {len(y)})", va="center", color=INK)
ax.set(title="Class balance (training set)", xlim=(0, 1)); pct_axis(ax, "x"); ax.grid(axis="y", visible=False)
save(fig, "01_target.png")
md += ["## Target\n",
       f"- Advanced fibrosis (LSM ≥ {LSM_ADVANCED} kPa): **{y.mean():.1%}** ({y.sum()} cases) → strongly imbalanced, so plain accuracy is "
       f"misleading (always answering 'healthy' would score {1 - y.mean():.1%}). Evaluation focuses on sensitivity, NPV, ROC-AUC and PR-AUC.",
       f"- LSM is right-skewed (skew {stats.skew(train['LSM_KPA']):.1f}); log(LSM) skew {stats.skew(train['LOG_LSM']):.1f}, so the regression "
       "(tracking tool) is fitted on log(LSM).\n"]

# ----------------------------------------------------------------------------- 02 FIB-4 zones
zones = ["low", "grey", "high"]
zt = train[train["FIB4_ZONE"].isin(zones)]
share = zt["FIB4_ZONE"].value_counts(normalize=True).reindex(zones)
prev = zt.groupby("FIB4_ZONE")["ADVANCED_FIBROSIS"].mean().reindex(zones)
cases = zt.groupby("FIB4_ZONE")["ADVANCED_FIBROSIS"].sum().reindex(zones)
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
ax = axes[0]
ok = train["FIB4"].notna()
for v, col, lab in [(0, BLUE, "No advanced fibrosis"), (1, ORANGE, "Advanced fibrosis")]:
    m = ok & (y == v)
    ax.scatter(train.loc[m, "FIB4"], train.loc[m, "LSM_KPA"], s=7 if v == 0 else 12, color=col, alpha=0.3 if v == 0 else 0.7, edgecolors="none", label=lab)
ax.set_xscale("log"); ax.set_yscale("log")
ax.axvspan(FIB4_LOW, FIB4_HIGH, color=GRID, alpha=0.6, zorder=0)
ax.axhline(LSM_ADVANCED, color=INK, ls="--", lw=1)
for a in (ax.xaxis, ax.yaxis):
    a.set_major_formatter(matplotlib.ticker.ScalarFormatter()); a.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xticks([0.3, 1.3, 2.67, 10]); ax.set_yticks([2, 5, 9.7, 20, 50])
ax.text(np.sqrt(FIB4_LOW * FIB4_HIGH), 60, "grey\nzone", ha="center", fontsize=9, color=INK2, fontweight="bold")
ax.set(title="FIB-4 vs measured stiffness", xlabel="FIB-4 (log scale)", ylabel="LSM kPa (log scale)"); ax.legend(loc="lower right", fontsize=8)
ax = axes[1]
ax.bar(zones, share.values, color=[BLUE, MUTED, ORANGE], width=0.6)
for i, (s, p) in enumerate(zip(share.values, prev.values)):
    ax.text(i, s + 0.01, f"{s:.1%} of people\n{p:.1%} have adv. fibrosis", ha="center", fontsize=9, color=INK2)
ax.set(title="FIB-4 zones (1.30 / 2.67)", ylabel="Share of training set", ylim=(0, 0.9)); pct_axis(ax); ax.grid(axis="x", visible=False)
ax = axes[2]
cs = cases / cases.sum()
ax.bar(zones, cs.values, color=[BLUE, MUTED, ORANGE], width=0.6)
for i, (s, c) in enumerate(zip(cs.values, cases.values)):
    ax.text(i, s + 0.01, f"{c} cases ({s:.0%})", ha="center", fontsize=9, color=INK2)
ax.set(title="Where the advanced-fibrosis cases are", ylabel="Share of all cases", ylim=(0, 0.7)); pct_axis(ax); ax.grid(axis="x", visible=False)
save(fig, "02_fib4_zones.png")
r_fib4 = stats.spearmanr(train["FIB4"], train["LSM_KPA"], nan_policy="omit")[0]
md += ["## FIB-4 and its grey zone\n",
       f"- FIB-4 zones: low {share['low']:.1%}, **grey {share['grey']:.1%}**, high {share['high']:.1%} of adults.",
       f"- Advanced-fibrosis prevalence: low {prev['low']:.1%}, grey {prev['grey']:.1%}, high {prev['high']:.1%}.",
       f"- **{cs['low']:.0%} of all cases sit in FIB-4's *low-risk* zone** and {cs['grey']:.0%} in the grey zone; only {cs['high']:.0%} are flagged high.",
       f"- FIB-4 correlates only weakly with measured stiffness (Spearman ρ = {r_fib4:.2f}).",
       "- NHANES is a general-population sample; clinic populations have more grey-zone patients (the 30–40 % in the literature).\n"]

# ----------------------------------------------------------------------------- 03 AST/ALT ratio ("flipped ratio") and key markers
key = [("AST_ALT", "AST/ALT ratio"), ("FIB4", "FIB-4"), ("APRI", "APRI"), ("PLATELETS", "Platelets (10³/µL)"),
       ("GGT", "GGT (U/L)"), ("BMI", "BMI (kg/m²)"), ("HBA1C", "HbA1c (%)"), ("AGE", "Age (years)")]
fig, axes = plt.subplots(2, 4, figsize=(17, 8))
for ax, (c, lab) in zip(axes.ravel(), key):
    data = [train.loc[y == k, c].dropna() for k in (0, 1)]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.5),
                    whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
    for patch, col in zip(bp["boxes"], [BLUE, ORANGE]):
        patch.set(facecolor=col, edgecolor=SURF, alpha=0.9)
    if c == "AST_ALT":
        ax.axhline(1, color=INK, ls=":", lw=1); ax.text(2.45, 1.02, "ratio = 1", fontsize=8, color=INK2, ha="right")
    ax.set_xticks([1, 2]); ax.set_xticklabels(["No adv. fibrosis", "Advanced fibrosis"]); ax.set(title=lab); ax.grid(axis="x", visible=False)
save(fig, "03_key_markers.png")
flipped = train["AST_ALT"] > 1
p_flip, p_norm = y[flipped].mean(), y[~flipped & train["AST_ALT"].notna()].mean()
md += ["## The AST/ALT ratio (\"flipped ratio\")\n",
       f"- AST/ALT > 1: advanced fibrosis in {p_flip:.1%}; AST/ALT ≤ 1: {p_norm:.1%}.",
       ("- In this general-population sample the flipped ratio is **not** a red flag on its own: most stiff livers here come with "
        "obesity and fatty liver, which raise ALT more than AST. The textbook signal (AST > ALT) belongs mainly to advanced cirrhosis "
        "and alcohol-related disease, which are rare in NHANES. The ratio is still offered to the model, which can use it in combination "
        "with other markers (see the SHAP plots)." if p_flip < p_norm else
        "- The flipped ratio is associated with a higher prevalence, consistent with its use as a clinical red flag.") + "\n"]

# Table 1 - effect sizes
rows = []
for c in FEATURES:
    a, b = train.loc[y == 0, c].dropna(), train.loc[y == 1, c].dropna()
    pooled = np.sqrt((a.var() + b.var()) / 2)
    rows.append((c, a.median(), b.median(), (b.mean() - a.mean()) / pooled if pooled > 0 else 0, stats.mannwhitneyu(a, b).pvalue))
t1 = pd.DataFrame(rows, columns=["feature", "median_no_adv_fibrosis", "median_adv_fibrosis", "SMD", "p_mannwhitney"]).sort_values("SMD", key=abs, ascending=False)
t1.to_csv(REP / "table1_advanced_fibrosis.csv", index=False)
md += ["## Largest differences, advanced fibrosis vs not (standardised mean difference)\n",
       "| feature | median (no) | median (yes) | SMD |", "|---|---|---|---|"]
md += [f"| {r.feature} | {r.median_no_adv_fibrosis:.2f} | {r.median_adv_fibrosis:.2f} | {r.SMD:+.2f} |" for r in t1.head(15).itertuples()]
md.append("")

# ----------------------------------------------------------------------------- 04 prevalence by subgroup
t = train.copy()
t["BMI_CAT"] = pd.cut(t["BMI"], [0, 25, 30, 35, 100], labels=["<25", "25-30", "30-35", "≥35"], right=False)
t["AGE_GRP"] = pd.cut(t["AGE"], [18, 30, 40, 50, 60, 70, 81], labels=["18-29", "30-39", "40-49", "50-59", "60-69", "70-80"], right=False)
t["SEX"] = t["MALE"].map({1: "Male", 0: "Female"})
t["DIABETES"] = t["DIABETES_DX"].map({0.0: "No", 1.0: "Yes"})
groups = [("BMI_CAT", "BMI category"), ("AGE_GRP", "age group"), ("SEX", "sex"), ("RACE_ETH", "race / ethnicity"),
          ("CYCLE", "survey cycle"), ("DIABETES", "diagnosed diabetes")]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
md.append("## Prevalence of advanced fibrosis by subgroup\n")
for ax, (g, title) in zip(axes.ravel(), groups):
    s = t.groupby(g, observed=True)["ADVANCED_FIBROSIS"].mean()
    ax.bar(range(len(s)), s.values, color=BLUE, width=0.6)
    for i, v in enumerate(s.values):
        ax.text(i, v + 0.004, f"{v:.1%}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(s))); ax.set_xticklabels(s.index, rotation=25 if g == "RACE_ETH" else 0, ha="right" if g == "RACE_ETH" else "center", fontsize=9)
    ax.set(title=f"By {title}", ylim=(0, max(0.3, s.max() * 1.25))); pct_axis(ax); ax.grid(axis="x", visible=False)
    md.append(f"- {title}: " + ", ".join(f"{k}: {v:.1%}" for k, v in s.items()))
save(fig, "04_prevalence_by_group.png")
md.append("")

# ----------------------------------------------------------------------------- 05 correlations with log LSM
corr = pd.Series({c: stats.spearmanr(train[c], train["LOG_LSM"], nan_policy="omit")[0] for c in FEATURES})
s = corr.reindex(corr.abs().sort_values().index).tail(20)
fig, ax = plt.subplots(figsize=(9, 7.5))
ax.barh(s.index, s.values, color=[BLUE if v > 0 else MUTED for v in s.values], height=0.65)
for i, v in enumerate(s.values):
    ax.text(v + (0.008 if v >= 0 else -0.008), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK2)
ax.axvline(0, color=AXIS, lw=1); ax.set(title="Top 20 Spearman correlations with log(liver stiffness)", xlim=(-0.5, 0.55))
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", labelsize=9)
save(fig, "05_correlation_with_stiffness.png")
corr.sort_values(key=abs, ascending=False).to_csv(REP / "feature_stiffness_correlations.csv", header=["spearman_rho"])
md += ["## Correlation with log(LSM)\n", ", ".join(f"{k} {v:+.2f}" for k, v in corr.reindex(corr.abs().sort_values(ascending=False).index).head(12).items()) + "\n"]

# ----------------------------------------------------------------------------- 06 collinearity
top = corr.abs().sort_values(ascending=False).head(20).index
cm = train[top].corr(method="spearman")
fig, ax = plt.subplots(figsize=(10.5, 9))
im = ax.imshow(cm, cmap=DIVERGING, vmin=-1, vmax=1)
ax.set_xticks(range(len(top))); ax.set_xticklabels(top, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=8); ax.grid(False)
for i in range(len(top)):
    for j in range(len(top)):
        if i != j and abs(cm.iloc[i, j]) >= 0.6:
            ax.text(j, i, f"{cm.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color="white" if abs(cm.iloc[i, j]) > 0.75 else INK)
cb = fig.colorbar(im, ax=ax, shrink=0.75); cb.outline.set_visible(False); cb.set_label("Spearman ρ", color=INK2)
ax.set_title("Inter-feature correlation (top 20 stiffness-related features)")
save(fig, "06_collinearity.png")

# ----------------------------------------------------------------------------- 07 missingness
miss = train[FEATURES].isna().mean().sort_values(ascending=False)
miss = miss[miss > 0].head(20)
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(miss.index[::-1], miss.values[::-1], color=BLUE, height=0.6)
for i, v in enumerate(miss.values[::-1]):
    ax.text(v + 0.002, i, f"{v:.1%}", va="center", fontsize=8, color=INK2)
pct_axis(ax, "x"); ax.set(title="Missing values per feature (top 20) → filled by MICE inside the model"); ax.grid(axis="y", visible=False)
save(fig, "07_missingness.png")
md += ["## Missing data\n",
       f"- {(train[FEATURES].isna().any(axis=1)).mean():.1%} of training rows have at least one missing predictor; the worst feature is "
       f"{miss.idxmax()} ({miss.max():.1%}).",
       "- Filled by MICE (IterativeImputer: each missing value is predicted from the patient's other results), fitted on training folds only.\n"]

# ----------------------------------------------------------------------------- 08 balance / shift
def smd(a, b):
    s_ = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / s_ if s_ > 0 else 0.0


chk = pd.DataFrame({"train_vs_test": [smd(train[c].dropna(), test[c].dropna()) for c in FEATURES],
                    "cycle": [smd(train.loc[train.CYCLE == "2021-2023", c].dropna(), train.loc[train.CYCLE == "2017-2020", c].dropna()) for c in FEATURES]},
                   index=FEATURES)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, col, title in zip(axes, chk.columns, ["Train vs test balance", "Cycle shift: 2021-23 vs 2017-20 (train)"]):
    s = chk[col].reindex(chk[col].abs().sort_values().index).tail(20)
    ax.barh(s.index, s.values, color=[ORANGE if abs(v) > 0.1 else BLUE for v in s.values], height=0.6)
    ax.axvspan(-0.1, 0.1, color=GRID, alpha=0.6, zorder=0)
    ax.set(title=title, xlabel="Standardised mean difference", xlim=(-0.5, 0.5)); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", labelsize=8)
fig.text(0.5, 0.005, "Shaded band = |SMD| < 0.1 (negligible). Orange bars exceed it.", ha="center", color=MUTED, fontsize=9)
save(fig, "08_balance_checks.png")
shift = chk["cycle"].abs().sort_values(ascending=False)
md += ["## Bias / balance checks\n",
       f"- Train vs test: max |SMD| = {chk['train_vs_test'].abs().max():.3f} ({chk['train_vs_test'].abs().idxmax()}) — balanced.",
       "- Survey-cycle shift (|SMD| > 0.1): " + (", ".join(f"{k} ({chk.loc[k, 'cycle']:+.2f})" for k in shift[shift > 0.1].index) or "none"),
       "- Race/ethnicity and income are **not** model inputs; they are kept only to audit fairness.\n"]

(REP / "eda_summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
