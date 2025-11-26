# AI in Mental Health – Warp Project Guide

## Overview
This repository contains a small Streamlit application that estimates a users mental health risk score based on basic lifestyle and work-related inputs, then generates recommendations and a downloadable PDF report. The project is built around a trained voting classifier model and a preprocessing pipeline saved as pickled artifacts.

## Repository structure
- `app.py`  main Streamlit application.
- `requirements.txt`  Python dependencies needed to run the app.
- `models/`
  - `new_dt_xgb_voting_classifier.pkl`  trained DT + XGBoost voting classifier pipeline.
  - `new_preprocessor.pkl`  preprocessing pipeline for the model.
  - `new_README.txt`  documentation describing the model, preprocessing, and how to reuse them.

## Main application: `app.py`
The Streamlit app does the following:
- Configures the page with a wide layout and the title **"AI in Mental Health"**.
- Attempts to load a model artifact using `joblib.load(model_filename)` (see **Model artifacts** section below).
- Optionally loads `Mental Health Dataset.csv` (if present) to populate a country dropdown; otherwise, it falls back to a small default list of countries.
- Collects user input from the sidebar:
  - `Age`
  - `Gender` (`Male` or `Female`)
  - `Country` (from dataset or fallback list)
  - `Sleep Hours (per day)`
  - `Working Hours (per day)`
  - `Work Pressure (1–5)`
- When **Predict Mental Health Risk** is clicked, it uses simple rule-based logic on sleep, working hours, and work pressure to derive:
  - `num_bad_conditions` (0–3)
  - `predicted_yes_count` (mapped from `num_bad_conditions`)
  - `treatment_needed` ("Yes" if `predicted_yes_count >= 6`, otherwise "No").
- Generates human-readable recommendations (e.g., seek professional help, improve sleep, reduce work hours, manage stress) and displays them along with the score and treatment flag.
- Builds a PDF report with the inputs, predicted score, treatment recommendation, and bullet-point suggestions using `reportlab`, then exposes it as a `Download PDF Report` button.
- Renders a contextual scatter plot (synthetic data plus the current users point) with Matplotlib to visualize age vs. mental health risk score.

### Notes on model usage
Although the app loads a model file via `joblib.load`, the current prediction logic in `streamlit_app (1).py` is **rule-based** and does not call the models `.predict` method. The model is therefore currently unused for inference in this script, but the infrastructure is in place if you choose to integrate it.

The app expects the model files (`new_dt_xgb_voting_classifier.pkl`, `new_preprocessor.pkl`) to be present in the working directory where Streamlit is run. Right now those files live under `models/`, so either:
- Copy the `.pkl` files next to `streamlit_app (1).py`, or
- Update `model_filename` (and any preprocessor-loading logic you add) to point to `models/new_dt_xgb_voting_classifier.pkl` and `models/new_preprocessor.pkl`.

## Model artifacts in `models/`
The `models/` folder contains the trained model and preprocessing pipeline along with usage instructions in `new_README.txt`:
- **Model:** a soft-voting `VotingClassifier` combining a `DecisionTreeClassifier` and an `XGBClassifier` (`xgboost`), trained to predict `Yes_Count` (a multi-class target representing mental health risk).
- **Preprocessing:**
  - Categorical: `gender` is one-hot encoded via `OneHotEncoder(handle_unknown="ignore")` inside a `ColumnTransformer`.
  - Numerical: `Age`, `sleep hours (per day)`, `working hours (per day)`, `work pressure (1-5)` are passed through as-is.
- **Expected input columns for the model (in original order):**
  - `Age`
  - `gender`
  - `sleep hours (per day)`
  - `working hours (per day)`
  - `work pressure (1-5)`

The README in `models/` also includes Colab-oriented sample code showing how to:
1. Import the necessary `sklearn`, `xgboost`, and pipeline classes.
2. Load the pickled pipeline with `joblib.load`.
3. Construct a `pandas.DataFrame` with the required columns.
4. Call `.predict` to obtain `Yes_Count` predictions.

## Dependencies
Dependencies are listed in `requirements.txt`:
- `streamlit`  web app framework for the UI.
- `pandas`, `numpy`  data handling and numerics.
- `scikit-learn==1.3.2`  preprocessing, pipelines, and the decision tree / voting classifier components.
- `xgboost==1.7.6`  gradient-boosted tree model used in the voting classifier.
- `matplotlib`  plotting for the contextual age vs. risk scatter plot.
- `reportlab`  PDF generation for the downloadable report.
- `joblib==1.3.2`  serialization/deserialization of the trained model pipeline.

## Running the app locally
1. **Create and activate a virtual environment (optional but recommended).** On Windows PowerShell:
   - Create: `python -m venv .venv`
   - Activate: `.venv\\Scripts\\Activate.ps1`
2. **Install dependencies** using the provided requirements file:
   - `pip install -r requirements.txt`
3. **Ensure model files are discoverable** by the app:
   - Keep `models\\new_dt_xgb_voting_classifier.pkl` and `models\\new_preprocessor.pkl` in the `models/` folder; `app.py` now references them via `models/...` paths.
4. **Optionally provide the dataset** `Mental Health Dataset.csv` in the project root if you want real country values in the dropdown. Without it, the app falls back to a small hardcoded list of countries.
5. **Run the Streamlit app** from the project root directory:
   - `streamlit run app.py`

## Future improvements / integration ideas
- **Use the trained model for predictions:** Replace the rule-based risk logic with calls to `loaded_model.predict` on a `DataFrame` constructed from the sidebar inputs, respecting the feature order described in `new_README.txt`.
- **Refine file naming and paths:**
  - Standardize how model artifacts are located (e.g., using a constant `MODELS_DIR = "models"`).
- **Improve validation and UX:** Add stricter validation for input ranges and more nuanced recommendations or educational content around mental health resources.

This `warp.md` is intended as a high-level guide for anyone using Warp Agents on this project so they can quickly understand the structure, how to run the app, and how the model artifacts fit into the overall design.