"""
Silent Liver ML Model - simple web front end (Gradio).

Run locally:   python app/app.py               -> opens http://127.0.0.1:7860
Run in Colab:  colab/06_frontend.ipynb          (shows the app in the notebook + a temporary share link)

The app only USES the trained model in models/silent_liver_model.joblib - nothing is trained or changed.
Derived features are computed with exactly the same formulas as src/01_clean.py. Any value left blank is
filled by the model's own MICE imputer, the same way missing values were handled in the training data.
Research prototype for a student project - not a medical device.
"""
import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # the saved model is a liver_utils.SilentLiverModel
import gradio as gr  # noqa: E402
import shap  # noqa: E402
from liver_utils import FIB4_HIGH, FIB4_LOW, LSM_ADVANCED  # noqa: E402

MODEL = joblib.load(ROOT / "models" / "silent_liver_model.joblib")

# The model was trained and tested on people with >= 70 % of their 73 values recorded. When the form leaves most
# values blank, its MICE imputer can extrapolate to impossible values (e.g. HDL 356 mg/dL) and give absurd 0 %/100 %
# risks. So every value the model has to ESTIMATE is kept inside the range seen in 98 % of training patients
# (1st-99th percentile). Values the user types in are never changed. (Chosen on training patients: with only the
# required fields, absurd answers fell from 88 % to 0 % and the ranking AUC rose from 0.69 to 0.82.)
_TRAIN = pd.read_csv(ROOT / "data" / "processed" / "train.csv", usecols=MODEL.input_features)
EST_LOW, EST_HIGH = _TRAIN.quantile(0.01), _TRAIN.quantile(0.99)


def fill_blanks(row):
    """Model's own MICE imputer, then estimated values clipped to the 1st-99th percentile of the training data."""
    filled = MODEL.impute(row)
    estimated = row.isna()
    return filled.where(~estimated, filled.clip(EST_LOW, EST_HIGH, axis=1))

# key, label, minimum, maximum, group   (ranges cover every value seen in the NHANES data)
FIELDS = [
    ("AGE", "Age (years)", 18, 80, "required"),
    ("HEIGHT", "Height (cm)", 120, 220, "required"),
    ("WEIGHT", "Weight (kg)", 30, 300, "required"),
    ("WAIST", "Waist circumference (cm)", 40, 200, "required"),
    ("AST", "AST (U/L)", 1, 2000, "required"),
    ("ALT", "ALT (U/L)", 1, 2000, "required"),
    ("PLATELETS", "Platelets (10³/µL)", 5, 1000, "required"),
    ("HIP", "Hip circumference (cm)", 50, 200, "recommended"),
    ("GGT", "GGT (U/L)", 1, 3000, "recommended"),
    ("HBA1C", "HbA1c (%)", 3, 20, "recommended"),
    ("GLUCOSE", "Glucose (mg/dL)", 20, 800, "recommended"),
    ("TRIGLYCERIDES", "Triglycerides (mg/dL)", 10, 5000, "recommended"),
    ("CHOLESTEROL", "Total cholesterol (mg/dL)", 50, 600, "recommended"),
    ("HDL", "HDL cholesterol (mg/dL)", 5, 200, "recommended"),
    ("BILIRUBIN", "Total bilirubin (mg/dL)", 0.1, 30, "recommended"),
    ("SBP", "Systolic BP (mmHg)", 60, 260, "optional"),
    ("DBP", "Diastolic BP (mmHg)", 20, 160, "optional"),
    ("PULSE", "Pulse (beats/min)", 30, 200, "optional"),
    ("ALP", "Alkaline phosphatase (U/L)", 10, 1500, "optional"),
    ("ALBUMIN", "Albumin (g/dL)", 1, 7, "optional"),
    ("TOTAL_PROTEIN", "Total protein (g/dL)", 3, 12, "optional"),
    ("CREATININE", "Creatinine (mg/dL)", 0.1, 20, "optional"),
    ("URIC_ACID", "Uric acid (mg/dL)", 0.5, 20, "optional"),
    ("CPK", "CPK (U/L)", 5, 20000, "optional"),
    ("IRON", "Iron (µg/dL)", 5, 500, "optional"),
    ("RBC", "Red blood cells (10⁶/µL)", 1.5, 9, "optional"),
    ("LYMPH_PCT", "Lymphocytes (%)", 1, 95, "optional"),
    ("MCHC", "MCHC (g/dL)", 20, 45, "optional"),
    ("ARM_CIRC", "Upper-arm circumference (cm)", 15, 70, "optional"),
    ("LEG_LEN", "Upper-leg length (cm)", 20, 60, "optional"),
    ("DRINKS_PER_WEEK", "Alcoholic drinks per week", 0, 150, "optional"),
]
NUM_KEYS = [f[0] for f in FIELDS]
REQUIRED = [f[0] for f in FIELDS if f[4] == "required"]
LABELS = {f[0]: f[1].split(" (")[0] for f in FIELDS}
LABELS.update({"FLI": "Fatty Liver Index", "HSI": "Hepatic Steatosis Index", "FIB4": "FIB-4", "APRI": "APRI",
               "WHTR": "Waist/height ratio", "WHR": "Waist/hip ratio", "AST_ALT": "AST/ALT ratio", "TG_HDL": "TG/HDL ratio",
               "NON_HDL": "Non-HDL cholesterol", "TYG": "TyG index", "BMI": "BMI", "MALE": "Sex (male)",
               "DIABETES_DX": "Diagnosed diabetes", "PREDIABETES_DX": "Prediabetes", "ON_INSULIN": "On insulin",
               "ON_DIABETES_PILLS": "On diabetes pills", "SMOKING": "Smoking", "VIRAL_HEPATITIS": "Viral hepatitis",
               "HEAVY_ALCOHOL": "Heavy alcohol use"})
DIABETES = ["No", "Yes", "Borderline / prediabetes", "Unknown"]
SMOKING = ["Never", "Former", "Current", "Unknown"]
HEPATITIS = ["No", "Yes", "Unknown"]


# ----------------------------------------------------------------------------- features
def build_row(nums, sex, diabetes, insulin, pills, smoking, hepatitis):
    """One-row DataFrame with the model's 73 input columns (blank -> NaN, filled later by MICE)."""
    out = pd.DataFrame([{f: np.nan for f in MODEL.input_features}], dtype=float)
    for k, v in nums.items():
        out[k] = np.nan if v is None else float(v)
    out["MALE"] = 1.0 if sex == "Male" else 0.0
    out["BMI"] = round(out["WEIGHT"].iloc[0] / (out["HEIGHT"].iloc[0] / 100) ** 2, 1)

    # diabetes questionnaire, coded as in src/01_clean.py (answered -> insulin/pills default to "no")
    if diabetes != "Unknown":
        out["DIABETES_DX"] = 1.0 if diabetes == "Yes" else 0.0
        out["PREDIABETES_DX"] = 1.0 if diabetes.startswith("Borderline") else 0.0
        out["ON_INSULIN"] = 1.0 if insulin else 0.0
        out["ON_DIABETES_PILLS"] = 1.0 if pills else 0.0
    if smoking != "Unknown":
        out["SMOKING"] = float(SMOKING.index(smoking))
    if hepatitis != "Unknown":
        out["VIRAL_HEPATITIS"] = 1.0 if hepatitis == "Yes" else 0.0
    drinks = out["DRINKS_PER_WEEK"]
    out["HEAVY_ALCOHOL"] = np.where(drinks.isna(), np.nan,
                                    ((out["MALE"] == 1) & (drinks > 14)) | ((out["MALE"] == 0) & (drinks > 7))).astype(float)

    # derived features - same formulas as src/01_clean.py
    out["WHTR"] = out["WAIST"] / out["HEIGHT"]
    out["WHR"] = out["WAIST"] / out["HIP"]
    out["AST_ALT"] = out["AST"] / out["ALT"].replace(0, np.nan)
    out["TG_HDL"] = out["TRIGLYCERIDES"] / out["HDL"]
    out["NON_HDL"] = out["CHOLESTEROL"] - out["HDL"]
    out["TYG"] = np.log(out["TRIGLYCERIDES"] * out["GLUCOSE"] / 2)
    out["FIB4"] = out["AGE"] * out["AST"] / (out["PLATELETS"] * np.sqrt(out["ALT"].replace(0, np.nan)))
    out["APRI"] = (out["AST"] / 40) / out["PLATELETS"] * 100
    out["HSI"] = 8 * out["ALT"] / out["AST"] + out["BMI"] + 2 * out["DIABETES_DX"].fillna(0) + 2 * (1 - out["MALE"])
    z = (0.953 * np.log(out["TRIGLYCERIDES"]) + 0.139 * out["BMI"] + 0.718 * np.log(out["GGT"].clip(lower=1))
         + 0.053 * out["WAIST"] - 15.745)
    out["FLI"] = 100 / (1 + np.exp(-z))
    return out.replace([np.inf, -np.inf], np.nan)


# ----------------------------------------------------------------------------- prediction
UNITS = {f[0]: f[1].split(" (")[1].rstrip(")") for f in FIELDS if " (" in f[1]}

# Related measurements are reported together: the model spreads credit across correlated inputs (e.g. weight, waist,
# hip), so single values can look contradictory, while each group's total is meaningful. SHAP values add up exactly,
# so a group's effect is the exact sum of its members' effects.
GROUPS = {
    "Body size and shape": ["WEIGHT", "HEIGHT", "BMI", "WAIST", "HIP", "WHTR", "WHR", "ARM_CIRC", "ARM_LEN", "LEG_LEN"],
    "Liver blood tests": ["AST", "ALT", "AST_ALT", "GGT", "ALP", "BILIRUBIN", "ALBUMIN", "TOTAL_PROTEIN", "GLOBULIN", "LDH"],
    "Liver scarring scores (FIB-4, APRI, platelets)": ["FIB4", "APRI", "PLATELETS"],
    "Fatty-liver scores": ["FLI", "HSI"],
    "Blood sugar and diabetes": ["GLUCOSE", "HBA1C", "DIABETES_DX", "PREDIABETES_DX", "ON_INSULIN", "ON_DIABETES_PILLS"],
    "Blood fats": ["TRIGLYCERIDES", "CHOLESTEROL", "HDL", "NON_HDL", "TG_HDL", "TYG"],
    "Age and sex": ["AGE", "MALE"],
    "Blood pressure and pulse": ["SBP", "DBP", "PULSE"],
    "Alcohol, smoking and hepatitis": ["DRINKS_PER_WEEK", "HEAVY_ALCOHOL", "SMOKING", "VIRAL_HEPATITIS"],
}
_grouped = {f for fs in GROUPS.values() for f in fs}
GROUPS["Other blood tests"] = [f for f in MODEL.input_features if f not in _grouped]
# values worth quoting to the patient (inputs and familiar indices, not internal ratios)
QUOTABLE = set(NUM_KEYS) | {"BMI", "MALE", "DIABETES_DX", "FIB4", "SMOKING", "VIRAL_HEPATITIS"}


def group_effects(expl_values, feature_names, filled, estimated):
    """Exact SHAP effect of each group of related inputs, plus the patient's own values to quote for it."""
    contrib = pd.Series(expl_values, index=feature_names)
    rows = []
    for g, members in GROUPS.items():
        members = [m for m in members if m in contrib.index]
        total = float(contrib[members].sum())
        own = [m for m in members if m in QUOTABLE and m not in estimated]
        own = sorted(own, key=lambda m: -abs(contrib[m]))[:3]
        quote = ", ".join(f"{LABELS.get(m, m)} {describe(m, filled[m].iloc[0])}" for m in own)
        rows.append((g, total, quote, bool(own)))
    return pd.DataFrame(rows, columns=["group", "effect", "values", "entered"]).set_index("group")


def describe(feature, value):
    """Human-readable value of one input for the patient summary."""
    if feature == "MALE":
        return "male" if value == 1 else "female"
    if feature in ("DIABETES_DX", "PREDIABETES_DX", "ON_INSULIN", "ON_DIABETES_PILLS", "VIRAL_HEPATITIS", "HEAVY_ALCOHOL"):
        return "yes" if value >= 0.5 else "no"
    if feature == "SMOKING":
        return SMOKING[int(round(value))].lower()
    unit = UNITS.get(feature, "")
    return f"{value:.3g} {unit}".strip() if abs(value) < 10 else f"{value:.0f} {unit}".strip()


def parse_number(text):
    """'' / None -> None (left blank); '12,5' -> 12.5; anything else that is not a number -> 'bad'."""
    if text is None or str(text).strip() == "":
        return None
    try:
        return float(str(text).strip().replace(",", "."))
    except ValueError:
        return "bad"


def predict(sex, *args):
    raw = dict(zip(NUM_KEYS, args[:len(NUM_KEYS)]))
    diabetes, insulin, pills, smoking, hepatitis = args[len(NUM_KEYS):]
    nums = {k: parse_number(v) for k, v in raw.items()}
    # only the ★ fields must be filled; every other field may be left blank
    missing = (["Sex"] if not sex else []) + [LABELS[k] for k in REQUIRED if nums[k] is None]
    # range checks apply only to values that were actually typed in
    problems = []
    for k, label, lo, hi, _ in FIELDS:
        v = nums[k]
        if v == "bad":
            problems.append(f"{label}: '{raw[k]}' is not a number")
        elif v is not None and not lo <= v <= hi:
            problems.append(f"{label}: {v:g} is outside the plausible range {lo:g}–{hi:g}")
    if missing or problems:
        msg = []
        if missing:
            msg.append("### Please fill in the required ★ fields\n" + ", ".join(missing))
        if problems:
            msg.append("### Please check these values\n" + "\n".join(f"- {p}" for p in problems))
        return "\n\n".join(msg), None

    row = build_row(nums, sex, diabetes, insulin, pills, smoking, hepatitis)
    estimated = [c for c in MODEL.input_features if pd.isna(row[c].iloc[0])]
    filled = fill_blanks(row)            # no blanks left, so the model's own imputer leaves it unchanged
    risk = float(MODEL.predict_risk(filled)[0])
    high = risk >= MODEL.threshold
    lsm = float(MODEL.predict_lsm(filled)[0])
    fib4 = float(row["FIB4"].iloc[0])
    risk_expl, _ = MODEL.explain(filled)

    # ---- patient-facing summary
    if high:
        verdict = ("### 🔴 HIGH risk\nThis patient should be **referred for a FibroScan** (liver stiffness scan) "
                   "to check for liver scarring.")
    else:
        verdict = ("### 🟢 LOW risk\nAdvanced liver scarring is **unlikely**. Routine check-ups are enough; "
                   "check again if weight, blood sugar or liver tests get worse.")
    if lsm < 8.2:
        stiff = "in the normal range, where significant scarring is unlikely"
        if high:
            stiff += (". The overall pattern of this patient's results still puts them at high risk, and estimated "
                      "stiffness tends to read low, so the scan is still advised")
    elif lsm < LSM_ADVANCED:
        stiff = "slightly raised: possible moderate scarring"
    elif lsm < 13.6:
        stiff = "in the range of **advanced scarring**"
    else:
        stiff = "in the range seen with **cirrhosis**"
    if fib4 < FIB4_LOW:
        fib4_txt = "low risk on FIB-4 alone"
        if high:
            fib4_txt += ". **FIB-4 alone would have missed this patient**"
    elif fib4 > FIB4_HIGH:
        fib4_txt = "high risk on FIB-4 alone"
    else:
        fib4_txt = "indeterminate: FIB-4 alone cannot decide for this patient"

    groups = group_effects(risk_expl.values[0], risk_expl.feature_names, filled, estimated)
    entered = groups[groups["entered"]]                   # only groups with values the user actually gave
    up = entered[entered["effect"] > 0.1].sort_values("effect", ascending=False).head(3)
    down = entered[entered["effect"] < -0.1].sort_values("effect").head(3)
    computed = ("Other blood tests", "Fatty-liver scores", "Liver scarring scores (FIB-4, APRI, platelets)")  # not typed in directly
    not_entered = [g.lower() for g in groups.index[~groups["entered"]] if g not in computed]
    pct = f"{risk:.0%}" if risk >= 0.005 else "under 1%"
    per100 = f"{round(risk * 100)}" if risk >= 0.005 else "fewer than 1"

    md = [f"## Risk of advanced liver fibrosis: **{pct}**",
          f"About **{per100} in 100** people with similar results have advanced liver scarring.",
          "", verdict, "",
          f"**Estimated liver stiffness:** {lsm:.1f} kPa, {stiff}.  ",
          f"**FIB-4 score:** {fib4:.2f}, {fib4_txt}.", ""]
    if len(up):
        md += ["**What raises this patient's risk:**"] + [f"- ⬆️ **{g}**: {r['values']}" for g, r in up.iterrows()] + [""]
    if len(down):
        md += ["**What lowers this patient's risk:**"] + [f"- ⬇️ **{g}**: {r['values']}" for g, r in down.iterrows()] + [""]
    if not_entered:
        md += [f"*Not entered: {', '.join(not_entered)}. Adding these makes the result more reliable.*", ""]
    md.append("<sub>Screening estimate only, not a diagnosis. A doctor should confirm it with a FibroScan or other tests.</sub>")

    # chart: the same groups (exact sums of SHAP values), so text and chart agree
    expl = shap.Explanation(values=groups["effect"].values, base_values=float(risk_expl.base_values[0]),
                            feature_names=[g if e else f"{g} (estimated)" for g, e in groups["entered"].items()])
    plt.close("all")
    shap.plots.waterfall(expl, max_display=len(groups), show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 6)
    fig.suptitle("What drives this patient's risk: red bars raise it, blue bars lower it", x=0.02, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return "\n".join(md), fig


# ----------------------------------------------------------------------------- example patients (test set)
def load_examples():
    path = ROOT / "data" / "processed" / "test.csv"
    if not path.exists():
        return {}, None
    test = pd.read_csv(path)
    full_risk = MODEL.predict_risk(test)
    grey, low, adv = test["FIB4_ZONE"] == "grey", test["FIB4_ZONE"] == "low", test["ADVANCED_FIBROSIS"] == 1
    picks = {
        "Grey-zone patient, highest model risk": int(np.argmax(np.where(grey, full_risk, -1))),
        "Grey-zone patient, lowest model risk": int(np.argmin(np.where(grey, full_risk, 2))),
        "FIB-4 says low risk, but has advanced fibrosis": int(np.argmax(np.where(low & adv, full_risk, -1))),
        "Typical adult (median model risk)": int(np.argsort(full_risk)[len(full_risk) // 2]),
    }
    return {f"{k} (SEQN {int(test['SEQN'].iloc[i])})": i for k, i in picks.items()}, (test, full_risk)


EXAMPLES, EXAMPLE_DATA = load_examples()


def fill_example(choice):
    if not choice or EXAMPLE_DATA is None:
        return [gr.update()] * (len(NUM_KEYS) + 7)
    test, full_risk = EXAMPLE_DATA
    i = EXAMPLES[choice]
    r = test.iloc[i]
    val = lambda c: "" if pd.isna(r[c]) else f"{round(float(r[c]), 2):g}"
    dia = ("Unknown" if pd.isna(r["DIABETES_DX"]) else "Yes" if r["DIABETES_DX"] == 1 else
           "Borderline / prediabetes" if r["PREDIABETES_DX"] == 1 else "No")
    smk = "Unknown" if pd.isna(r["SMOKING"]) else SMOKING[int(r["SMOKING"])]
    hep = "Unknown" if pd.isna(r["VIRAL_HEPATITIS"]) else ("Yes" if r["VIRAL_HEPATITIS"] == 1 else "No")
    note = (f"**Example patient loaded** (NHANES participant {int(r['SEQN'])}). Their real FibroScan result was "
            f"**{r['LSM_KPA']:.1f} kPa** ({'advanced fibrosis' if r['ADVANCED_FIBROSIS'] == 1 else 'no advanced fibrosis'}).")
    return ([note, "Male" if r["MALE"] == 1 else "Female"] + [val(k) for k in NUM_KEYS]
            + [dia, bool(r["ON_INSULIN"] == 1), bool(r["ON_DIABETES_PILLS"] == 1), smk, hep])


# ----------------------------------------------------------------------------- layout
def number(key):
    """Value box. A text box (not gr.Number) so that an empty optional field is always read as 'left blank'."""
    _, label, _, _, group = next(f for f in FIELDS if f[0] == key)
    if group == "required":
        return gr.Textbox(label=f"★ {label}", placeholder="required", max_lines=1)
    return gr.Textbox(label=label, placeholder="optional – leave blank if unknown", max_lines=1)


def build_app():
    with gr.Blocks(title="Silent Liver - fibrosis triage") as demo:
        gr.Markdown("# 🩺 Silent Liver - advanced fibrosis triage\n"
                    "Enter routine clinical values to estimate the risk of **advanced liver fibrosis** "
                    "(FibroScan stiffness ≥ 9.7 kPa) and the expected liver stiffness.\n\n"
                    "**Only the fields marked ★ are required.** Everything else can be left blank: the model "
                    "estimates missing values itself. Each extra value you add makes the prediction a little more accurate.")
        with gr.Row():
            with gr.Column(scale=1):
                example = gr.Dropdown(choices=list(EXAMPLES), value=None, label="Load an example patient from the test set (optional)")
                example_note = gr.Markdown()
                gr.Markdown("### ★ Required")
                sex = gr.Radio(["Female", "Male"], label="★ Sex", value=None)
                comps = {}
                req = [k for k in NUM_KEYS if k in REQUIRED]
                for i in range(0, len(req), 2):
                    with gr.Row():
                        for k in req[i:i + 2]:
                            comps[k] = number(k)
                with gr.Accordion("Recommended – optional, but improves accuracy", open=True):
                    diabetes = gr.Radio(DIABETES, label="Diabetes diagnosed by a doctor", value="Unknown")
                    rec = [f[0] for f in FIELDS if f[4] == "recommended"]
                    for i in range(0, len(rec), 2):
                        with gr.Row():
                            for k in rec[i:i + 2]:
                                comps[k] = number(k)
                with gr.Accordion("More optional values", open=False):
                    with gr.Row():
                        insulin = gr.Checkbox(label="Taking insulin")
                        pills = gr.Checkbox(label="Taking diabetes pills")
                    smoking = gr.Radio(SMOKING, label="Smoking", value="Unknown")
                    hepatitis = gr.Radio(HEPATITIS, label="Hepatitis B or C positive", value="Unknown")
                    opt = [f[0] for f in FIELDS if f[4] == "optional"]
                    for i in range(0, len(opt), 2):
                        with gr.Row():
                            for k in opt[i:i + 2]:
                                comps[k] = number(k)
                with gr.Row():
                    go = gr.Button("Predict", variant="primary")
                    clear = gr.Button("Clear")
            with gr.Column(scale=1):
                result = gr.Markdown("Fill in the form and press **Predict**.")
                plot = gr.Plot(label="SHAP explanation")

        nums = [comps[k] for k in NUM_KEYS]
        extras = [diabetes, insulin, pills, smoking, hepatitis]
        go.click(predict, inputs=[sex] + nums + extras, outputs=[result, plot])
        example.change(fill_example, inputs=example, outputs=[example_note, sex] + nums + extras)
        clear.click(lambda: [None, "", None] + [""] * len(nums) + ["Unknown", False, False, "Unknown", "Unknown",
                                                                   "Fill in the form and press **Predict**.", None],
                    outputs=[example, example_note, sex] + nums + extras + [result, plot])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a temporary public link")
    ap.add_argument("--port", type=int, default=None, help="default: first free port from 7860 upwards")
    args = ap.parse_args()
    build_app().launch(share=args.share, server_port=args.port, inbrowser=not args.share)
