# Silent Liver: liver fibrosis research prototype

This project uses routine health measurements from NHANES to estimate the risk of advanced liver fibrosis and predict liver stiffness. It includes a data preparation and model training workflow, evaluation reports, Colab notebooks, and a Gradio demo.

**Research prototype only. It is not a medical device and must not be used to diagnose, rule out, or make treatment decisions for an individual.** The test results are from a random holdout drawn from the same NHANES cycles as the training data; they are not external clinical validation.

## What is included

- `src/`: data download, cleaning, exploratory analysis, training, evaluation, and shared model code.
- `colab/`: notebook versions of the workflow.
- `app/`: local Gradio interface.
- `data/`: NHANES source tables and the processed cohort/train/test CSV files used by the supplied models and reports.
- `models/`: serialized final model and logistic-regression baseline.
- `reports/`: evaluation summaries, predictions, tables, and figures.

The included data are de-identified NHANES data. NHANES is collected and published by the US National Center for Health Statistics (NCHS), part of CDC. See the [NHANES website](https://www.cdc.gov/nchs/nhanes/) and the [NHANES data files](https://wwwn.cdc.gov/nchs/nhanes/).

## Run locally on Windows

Use Python 3.12. From this project directory, create and activate a virtual environment, then install the pinned dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The model files use Python package serialization. Keep the dependency versions in `requirements.txt` when loading the included model artifacts.

### Launch the demo

```powershell
python app/app.py
```

Open the local address printed by Gradio (normally `http://127.0.0.1:7860`). The app loads the saved model and training data from this project; keep `models/` and `data/processed/train.csv` in place. The example-patient selector uses `data/processed/test.csv`.

### Rebuild the analysis

The source NHANES files needed by the cleaning script are included under `data/raw/` and `data/external/`. To rebuild the processed data and analysis, run these commands from the project directory:

```powershell
python src/01_clean.py
python src/02_eda.py
python src/03_train.py
python src/04_evaluate.py
```

`03_train.py` performs cross-validation and hyperparameter search and can take substantially longer than launching the app. It overwrites the saved model and training reports. `src/00_download.py` downloads the extra NHANES tables into `data/external/` when they are missing; the required tables are already included.

The equivalent notebooks are in `colab/`. Run them in numerical order: `00` (optional), `01`, `02`, `03`, `04`, and optionally `05` for print-ready charts or `06` for the app. In Colab, upload or clone the whole project folder and update the `PROJECT_DIR` setting in a notebook if the folder is not at the default path.

## Reported evaluation

The supplied held-out test report contains 2,449 adults and 157 advanced-fibrosis cases. It reports ROC-AUC 0.835 for triage and 0.766 for the FIB-4 grey-zone subgroup. The selected threshold achieved 77.7% sensitivity on this test set, below its 80% training target. This illustrates that the operating point can vary across samples. See `reports/results.md` and `reports/training_report.md` for the full results and uncertainty intervals.

The tracking model's stiffness errors grow substantially at high measured stiffness. Its estimate should not be read as a substitute for FibroScan measurement.

## GitHub and reuse

The repository includes data, serialized models, and generated reports so the demo and documented workflow have their required artifacts. The full folder is approximately 122 MB; the largest individual file is approximately 35 MB, below GitHub's 100 MB per-file limit. If you later add larger files, use Git LFS or keep those artifacts outside Git.

No repository license is included. Public visibility on GitHub does not by itself grant permission to reuse the project's code or artifacts. Choose a license before inviting others to reuse or redistribute them, and check CDC/NCHS data terms for any use beyond this project.
