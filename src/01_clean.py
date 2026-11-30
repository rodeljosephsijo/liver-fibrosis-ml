"""
01_clean.py - Merge NHANES 2017-Mar 2020 (P_*) and Aug 2021-Aug 2023 (*_L) files,
clean them, engineer features, build the targets and write the 80/20 split.

Step 1 of the abstract's preprocessing ("Data filtering": only complete, reliable
elastography exams) and step 3 ("Feature engineering": AST/ALT ratio, FIB-4, ...)
happen here. Step 2 (MICE imputation) happens later, INSIDE the model pipeline, so it
is learned from training data only - missing values are deliberately left as NaN here.

Outputs (data/processed/):
    nhanes_liver_clean.csv   full cleaned analytic dataset
    train.csv / test.csv     80/20 stratified split
    cleaning_log.txt         cohort flow (how many rows dropped at each step)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"       # the original DEMO/BMX/BIOPRO/CBC/LUX files
EXT = ROOT / "data" / "external"  # extra official NHANES tables (see 00_download.py)
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
LSM_ADVANCED = 9.7      # kPa, advanced fibrosis (>= F3) by transient elastography, Eddowes et al. 2019 (Gastroenterology)
FIB4_LOW, FIB4_HIGH = 1.30, 2.67  # standard FIB-4 cut-offs for advanced fibrosis; in between = indeterminate "grey zone"

# file stem per cycle: (2017-2020 name, 2021-2023 name, folder)
TABLES = {
    "DEMO":   ("P_DEMO", "DEMO_L", RAW),
    "LUX":    ("P_LUX", "LUX_L", RAW),
    "BMX":    ("P_BMX", "BMX_L", RAW),
    "BIOPRO": ("P_BIOPRO", "BIOPRO_L", RAW),
    "CBC":    ("P_CBC", "CBC_L", RAW),
    "GHB":    ("P_GHB", "GHB_L", EXT),
    "HDL":    ("P_HDL", "HDL_L", EXT),
    "HSCRP":  ("P_HSCRP", "HSCRP_L", EXT),
    "BPXO":   ("P_BPXO", "BPXO_L", EXT),
    "DIQ":    ("P_DIQ", "DIQ_L", EXT),
    "ALQ":    ("P_ALQ", "ALQ_L", EXT),
    "SMQ":    ("P_SMQ", "SMQ_L", EXT),
    "HEPC":   ("P_HEPC", "HEPC_L", EXT),
    "HEPBD":  ("P_HEPBD", "HEPBD_L", EXT),
}

log_lines = []


def log(msg):
    print(msg)
    log_lines.append(msg)


def read_xpt(folder, stem):
    matches = [p for p in folder.iterdir() if p.stem.upper() == stem.upper() and p.suffix.lower() == ".xpt"]
    if not matches:
        raise FileNotFoundError(f"{stem}.xpt not found in {folder}")
    df = pd.read_sas(matches[0], format="xport", encoding="latin-1")
    # SAS XPORT stores 0 as ~5.4e-79 when read by pandas -> restore exact zeros
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-30, 0.0)
    # drop per-table weights; they are survey-design info, not predictors
    return df.drop(columns=[c for c in df.columns if c.startswith("WTPH")], errors="ignore")


def load_cycle(idx, label):
    merged = None
    for name, stems in TABLES.items():
        df = read_xpt(stems[2], stems[idx])
        assert df["SEQN"].is_unique, f"duplicate SEQN in {stems[idx]}"
        merged = df if merged is None else merged.merge(df, on="SEQN", how="left", suffixes=("", f"_{name}"))
    merged = merged.copy()
    merged["CYCLE"] = label
    return merged


# ----------------------------------------------------------------------------- load
p = load_cycle(0, "2017-2020")
l = load_cycle(1, "2021-2023")
log(f"Loaded 2017-2020: {len(p)} participants | 2021-2023: {len(l)} participants")
common = [c for c in p.columns if c in l.columns]
raw = pd.concat([p[common], l[common]], ignore_index=True)
assert raw["SEQN"].is_unique, "SEQN overlap between cycles"
log(f"Combined: {len(raw)} participants, {len(common)} shared columns")

# ----------------------------------------------------------------------------- cohort
steps = [
    ("Age >= 18", raw["RIDAGEYR"] >= 18),
    ("Not pregnant", raw["RIDEXPRG"] != 1),
    ("Elastography exam complete (LUAXSTAT=1)", raw["LUAXSTAT"] == 1),
    ("Liver stiffness (LSM) measured", raw["LUXSMED"].notna()),
    (">= 10 valid measurements", raw["LUANMVGP"] >= 10),
    ("Reliable LSM (IQR/median <= 30%)", raw["LUXSIQRM"] <= 30),
]
df = raw.copy()
for name, mask in steps:
    before = len(df)
    df = df[mask.loc[df.index]]
    log(f"  {name:45s}: {before:6d} -> {len(df):6d}")

# ----------------------------------------------------------------------------- features
out = pd.DataFrame({"SEQN": df["SEQN"].astype(int), "CYCLE": df["CYCLE"]})

# demographics (race / income kept ONLY for fairness auditing, never used as features)
out["AGE"] = df["RIDAGEYR"]
out["MALE"] = (df["RIAGENDR"] == 1).astype(int)
race_map = {1: "Mexican American", 2: "Other Hispanic", 3: "NH White", 4: "NH Black", 6: "NH Asian", 7: "Other/Multi"}
out["RACE_ETH"] = df["RIDRETH3"].map(race_map)
out["INCOME_PIR"] = df["INDFMPIR"]

# anthropometry
bmx = {"BMXWT": "WEIGHT", "BMXHT": "HEIGHT", "BMXBMI": "BMI", "BMXWAIST": "WAIST", "BMXHIP": "HIP",
       "BMXARMC": "ARM_CIRC", "BMXARML": "ARM_LEN", "BMXLEG": "LEG_LEN"}
for k, v in bmx.items():
    out[v] = df[k]

# biochemistry (conventional US units; SI duplicates dropped)
bio = {"LBXSATSI": "ALT", "LBXSASSI": "AST", "LBXSAPSI": "ALP", "LBXSGTSI": "GGT", "LBXSAL": "ALBUMIN",
       "LBXSTP": "TOTAL_PROTEIN", "LBXSGB": "GLOBULIN", "LBXSTB": "BILIRUBIN", "LBXSGL": "GLUCOSE",
       "LBXSTR": "TRIGLYCERIDES", "LBXSCH": "CHOLESTEROL", "LBXSUA": "URIC_ACID", "LBXSCR": "CREATININE",
       "LBXSBU": "BUN", "LBXSNASI": "SODIUM", "LBXSKSI": "POTASSIUM", "LBXSCLSI": "CHLORIDE",
       "LBXSC3SI": "BICARBONATE", "LBXSCA": "CALCIUM", "LBXSPH": "PHOSPHORUS", "LBXSIR": "IRON",
       "LBXSLDSI": "LDH", "LBXSCK": "CPK", "LBXSOSSI": "OSMOLALITY"}
for k, v in bio.items():
    out[v] = df[k]

# complete blood count (percentages + indices; absolute counts are redundant)
cbc = {"LBXWBCSI": "WBC", "LBXLYPCT": "LYMPH_PCT", "LBXMOPCT": "MONO_PCT", "LBXNEPCT": "NEUT_PCT",
       "LBXEOPCT": "EOS_PCT", "LBXBAPCT": "BASO_PCT", "LBXRBCSI": "RBC", "LBXHGB": "HEMOGLOBIN",
       "LBXHCT": "HEMATOCRIT", "LBXMCVSI": "MCV", "LBXMCHSI": "MCH", "LBXMC": "MCHC", "LBXRDW": "RDW",
       "LBXPLTSI": "PLATELETS", "LBXMPSI": "MPV"}
for k, v in cbc.items():
    out[v] = df[k]

# extra labs
out["HBA1C"] = df["LBXGH"]
out["HDL"] = df["LBDHDD"]
out["HSCRP"] = df["LBXHSCRP"]

# blood pressure: mean of available oscillometric readings
out["SBP"] = df[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1)
out["DBP"] = df[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1)
out["PULSE"] = df[["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]].mean(axis=1)

# diabetes questionnaire (7/9 = refused/don't know -> missing)
diq = df["DIQ010"].where(df["DIQ010"].isin([1, 2, 3]))
out["DIABETES_DX"] = diq.map({1: 1, 2: 0, 3: 0})
out["PREDIABETES_DX"] = diq.map({1: 0, 2: 0, 3: 1})
# skip pattern: insulin/pills only asked of some people -> not asked means "no"
out["ON_INSULIN"] = np.where(df["DIQ050"] == 1, 1, np.where(df["DIQ050"].isin([2]), 0, np.where(diq.notna(), 0, np.nan)))
out["ON_DIABETES_PILLS"] = np.where(df["DIQ070"] == 1, 1, np.where(diq.notna(), 0, np.nan))

# alcohol: drinks per week from frequency (ALQ121) x drinks per occasion (ALQ130)
freq_per_week = {0: 0, 1: 7, 2: 5.5, 3: 3.5, 4: 2, 5: 1, 6: 2.5 / 4.33, 7: 1 / 4.33,
                 8: 9 / 52, 9: 4.5 / 52, 10: 1.5 / 52}
fpw = df["ALQ121"].map(freq_per_week)
dpo = df["ALQ130"].where(df["ALQ130"].between(1, 15))
drinks = fpw * dpo
drinks = drinks.where(~(fpw == 0), 0.0)            # did not drink in past year
drinks = drinks.where(~(df["ALQ111"] == 2), 0.0)   # never drank
out["DRINKS_PER_WEEK"] = drinks
out["HEAVY_ALCOHOL"] = np.where(drinks.isna(), np.nan,
                                ((out["MALE"] == 1) & (drinks > 14)) | ((out["MALE"] == 0) & (drinks > 7))).astype(float)

# smoking: 0 never, 1 former, 2 current
smk = pd.Series(np.nan, index=df.index)
smk[df["SMQ020"] == 2] = 0
smk[(df["SMQ020"] == 1) & (df["SMQ040"] == 3)] = 1
smk[(df["SMQ020"] == 1) & (df["SMQ040"].isin([1, 2]))] = 2
out["SMOKING"] = smk

# viral hepatitis: HBsAg positive or HCV RNA positive
hbv = df["LBDHBG"].map({1: 1, 2: 0})
hcv = df["LBXHCR"].map({1: 1, 2: 0, 3: 0})
out["VIRAL_HEPATITIS"] = np.where(hbv.isna() & hcv.isna(), np.nan, ((hbv == 1) | (hcv == 1)).astype(float))

# ----------------------------------------------------------------------------- derived (row-wise, no leakage)
out["WHTR"] = out["WAIST"] / out["HEIGHT"]
out["WHR"] = out["WAIST"] / out["HIP"]
out["AST_ALT"] = out["AST"] / out["ALT"].replace(0, np.nan)
out["TG_HDL"] = out["TRIGLYCERIDES"] / out["HDL"]
out["NON_HDL"] = out["CHOLESTEROL"] - out["HDL"]
out["TYG"] = np.log(out["TRIGLYCERIDES"] * out["GLUCOSE"] / 2)
out["FIB4"] = out["AGE"] * out["AST"] / (out["PLATELETS"] * np.sqrt(out["ALT"].replace(0, np.nan)))
out["APRI"] = (out["AST"] / 40) / out["PLATELETS"] * 100
# Hepatic Steatosis Index (Lee 2010) and Fatty Liver Index (Bedogni 2006): published fixed formulas
out["HSI"] = 8 * out["ALT"] / out["AST"] + out["BMI"] + 2 * out["DIABETES_DX"].fillna(0) + 2 * (1 - out["MALE"])
z = (0.953 * np.log(out["TRIGLYCERIDES"]) + 0.139 * out["BMI"] + 0.718 * np.log(out["GGT"].clip(lower=1))
     + 0.053 * out["WAIST"] - 15.745)
out["FLI"] = 100 / (1 + np.exp(-z))

# ----------------------------------------------------------------------------- targets (from the FibroScan exam only)
# CAP (liver fat) and every other elastography variable are NOT kept: they come from the same
# exam as the target, so they could never be predictors.
out["LSM_KPA"] = df["LUXSMED"]                                        # regression target ("tracking tool")
out["LOG_LSM"] = np.log(out["LSM_KPA"])                                 # modelled on log scale (LSM is very skewed)
out["ADVANCED_FIBROSIS"] = (out["LSM_KPA"] >= LSM_ADVANCED).astype(int)  # classification target ("triage tool")

out = out.replace([np.inf, -np.inf], np.nan)

# ----------------------------------------------------------------------------- quality checks
TARGETS = ["LSM_KPA", "LOG_LSM", "ADVANCED_FIBROSIS"]
AUDIT = ["SEQN", "CYCLE", "RACE_ETH", "INCOME_PIR", "FIB4_ZONE"]
feat_cols = [c for c in out.columns if c not in TARGETS + AUDIT]

# drop participants missing most predictors (e.g. no blood draw)
row_missing = out[feat_cols].isna().mean(axis=1)
before = len(out)
out = out[row_missing <= 0.30]
log(f"  {'Rows with <= 30% predictors missing':45s}: {before:6d} -> {len(out):6d}")

# drop predictors missing for > 20% of the cohort
col_missing = out[feat_cols].isna().mean()
dropped = col_missing[col_missing > 0.20]
if len(dropped):
    log(f"Dropped high-missing features: {dropped.round(3).to_dict()}")
out = out.drop(columns=dropped.index)

# physiologically impossible values -> NaN (values are re-imputed inside the training pipeline)
plausible = {"BMI": (10, 90), "WAIST": (40, 200), "SBP": (60, 260), "DBP": (20, 160),
             "GLUCOSE": (20, 800), "HBA1C": (3, 20), "ALT": (1, 2000), "AST": (1, 2000)}
for c, (lo, hi) in plausible.items():
    if c in out:
        bad = ~out[c].between(lo, hi) & out[c].notna()
        if bad.any():
            log(f"  set {bad.sum()} implausible {c} values to NaN")
            out.loc[bad, c] = np.nan

dups = out.drop(columns=["SEQN"]).duplicated().sum()
log(f"Exact duplicate rows (excluding SEQN): {dups}")
out = out.drop_duplicates(subset=[c for c in out.columns if c != "SEQN"])

# FIB-4 risk zone (standard 1.30 / 2.67 cut-offs). Computed from routine data only; kept as an
# audit column for the grey-zone test (FIB-4 itself is a numeric predictor, the zone label is not).
out["FIB4_ZONE"] = np.select([out["FIB4"] < FIB4_LOW, out["FIB4"] > FIB4_HIGH], ["low", "high"], "grey")
out.loc[out["FIB4"].isna(), "FIB4_ZONE"] = "missing"

log(f"\nFinal analytic cohort: {len(out)} adults, {len([c for c in out.columns if c not in TARGETS + AUDIT])} predictors")
log(f"  by cycle: {out['CYCLE'].value_counts().to_dict()}")
log(f"  ADVANCED_FIBROSIS prevalence (LSM>={LSM_ADVANCED:g} kPa): {out['ADVANCED_FIBROSIS'].mean():.3f} ({out['ADVANCED_FIBROSIS'].sum()} cases)")
log(f"  LSM median (IQR): {out['LSM_KPA'].median():.1f} ({out['LSM_KPA'].quantile(.25):.1f}-{out['LSM_KPA'].quantile(.75):.1f}) kPa")
for z, d in out.groupby("FIB4_ZONE"):
    log(f"  FIB-4 zone {z:7s}: {len(d)/len(out):6.1%} of cohort, advanced fibrosis {d['ADVANCED_FIBROSIS'].mean():.1%}")

# ----------------------------------------------------------------------------- split
# stratify on outcome x FIB-4 zone x cycle so train and test share the same prevalence,
# the same grey-zone share and the same cycle mix
strata = out["ADVANCED_FIBROSIS"].astype(str) + "_" + out["FIB4_ZONE"] + "_" + out["CYCLE"]
train, test = train_test_split(out, test_size=0.20, random_state=RANDOM_STATE, stratify=strata)
assert set(train["SEQN"]).isdisjoint(test["SEQN"])
log(f"\nSplit: train {len(train)} ({len(train)/len(out):.0%}) | test {len(test)} ({len(test)/len(out):.0%})")
for name, d in [("train", train), ("test", test)]:
    log(f"  {name}: advanced fibrosis {d['ADVANCED_FIBROSIS'].mean():.3f} | FIB-4 grey zone {(d['FIB4_ZONE']=='grey').mean():.3f} | "
        f"male {d['MALE'].mean():.3f} | mean age {d['AGE'].mean():.1f} | 2021-23 share {(d['CYCLE']=='2021-2023').mean():.3f}")

out.to_csv(OUT / "nhanes_liver_clean.csv", index=False)
train.to_csv(OUT / "train.csv", index=False)
test.to_csv(OUT / "test.csv", index=False)
(OUT / "cleaning_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
print(f"\nSaved to {OUT}")
