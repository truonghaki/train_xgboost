# CICIoT2023 XGBoost Network Attack Detection

This project trains, validates, tests, and deploys an XGBoost classifier for CICIoT2023 attack type detection.

## Data

Expected files:

- `data/archive/CICIoT23/train/train.csv`
- `data/archive/CICIoT23/validation/validation.csv`
- `data/archive/CICIoT23/test/test.csv`

The pipeline reads the three splits separately. It fits preprocessing and label encoding on `train.csv`, tunes model configurations on `validation.csv`, and evaluates the selected model once on `test.csv`.

## Install

```powershell
python -m pip install -r requirements.txt
```

If `python` is not on PATH, use your Python executable explicitly.

## Train

Smoke test:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH="src"
python scripts/train_xgboost.py --nrows 5000
```

Full training:

```powershell
$env:PYTHONPATH="src"
python scripts/train_xgboost.py --top-k-features 35
```

Large-data stratified training, recommended when the full CSVs are too large:

```powershell
$env:PYTHONPATH="src"
python scripts/train_xgboost.py --max-rows-per-class 200000 --top-k-features 35
```

This creates sampled split files under `data/processed/CICIoT23_sampled/max_200000_per_class/`. The train, validation, and test splits are sampled independently, so validation/test data is still not used for fitting preprocessing or choosing labels from train.

Outputs:

- `models/xgb_attack_type.pkl`
- `models/label_encoder_attack.pkl`
- `models/feature_columns.pkl`
- `models/feature_medians.pkl`
- `models/model_metadata.json`
- `models/benign_baseline.json`
- `reports/eda_report.md`
- `reports/eda_report.json`
- `reports/training_results.json`
- `reports/feature_importance.csv`

## Predict

```powershell
$env:PYTHONPATH="src"
python scripts/predict.py --input data/archive/CICIoT23/test/test.csv --output reports/predictions.json
```

Each prediction includes:

- `attack_type`
- `risk_level`
- `confidence`
- abnormal features compared with the Benign baseline
- top model features by XGBoost importance

## Risk Engine

The project does not train a separate Risk Level model. It derives risk from:

- predicted Attack Type
- model confidence
- count of abnormal features versus the Benign baseline

Risk levels are `Informational`, `Low`, `Medium`, `High`, and `Critical`.

## Streamlit Graduation Demo

Run the professional Streamlit SOC demo:

```powershell
.\scripts\run_streamlit_app.ps1
```

Open:

```text
http://127.0.0.1:8501
```

Inside the Streamlit app you can:

- Start/stop the demo web server.
- Choose a defense-demo scenario: normal baseline, recon scan, SQL injection, XSS, brute force, HTTP flood, or mixed campaign.
- Fire the attack traffic directly from the UI.
- See raw attack logs, extracted CICIoT-like runtime features, prediction history, alerts, Attack Type, Risk Level, Confidence, abnormal features, web problem description, and mitigation recommendation.

Runtime pipeline:

```text
Runtime Log -> Feature Extraction -> XGBoost Prediction -> SHAP/Feature Importance -> Risk Engine -> Streamlit Dashboard
```

XGBoost is the only source for `Model Prediction`. Payload hints from logs are displayed separately and never override the model output. If model prediction and payload hint differ, the dashboard shows `prediction-hint mismatch`.

## Runtime Demo

Run the current Streamlit system:

```powershell
.\scripts\run_streamlit_app.ps1
```

Open `http://127.0.0.1:8501`. Inside the app you can:

- Start/stop the built-in demo web server.
- Capture PCAP with TShark from the selected interface.
- Extract raw packet CSV and normalized 46-feature flow CSV.
- Predict attack type with XGBoost and inspect abnormal features.

Runtime pipeline:

```text
PCAP/PCAPNG -> TShark packet CSV -> CICFlowMeter/TShark flow extraction -> 46 model features -> XGBoost prediction -> Streamlit result table
```

The dashboard no longer uses demo labels or attack hints as prediction labels. The model prediction is based on the 46 flow-level features.
