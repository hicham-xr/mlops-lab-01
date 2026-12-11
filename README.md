# MLOps Lab 01 - Customer Churn Pipeline

An end-to-end MLOps lab that turns a synthetic customer-churn experiment into a reproducible pipeline. The project covers data generation, preprocessing, model training, held-out evaluation, registration, REST serving, drift monitoring, and local model rollback.

## Overview

The pipeline uses a **Logistic Regression** model to predict whether a customer will churn (`1`) or remain active (`0`).

Main stages:

1. Generate a deterministic synthetic dataset.
2. Clean the data and run basic quality checks.
3. Split the data into train, validation, and test sets.
4. Train a preprocessing and classification pipeline.
5. Optimize the decision threshold on validation data.
6. Evaluate the candidate on held-out test data.
7. Promote the candidate only when it passes the configured gate.
8. Serve the active model through a FastAPI service.
9. Monitor recent predictions for numerical feature drift.
10. Restore an earlier accepted model when needed.

## Architecture

```text
raw.csv
  -> generate_data.py
  -> prepare_data.py
  -> train.py
       -> candidate.joblib
       -> candidate.json
  -> evaluate.py
       -> reports/metrics.json
  -> register.py
       -> versioned model + registry metadata
  -> FastAPI /predict
       -> logs/predictions.log
       -> monitor_drift.py

rollback.py -> restore an accepted model
```

## Project Structure

```text
mlops-lab-01/
├── src/
│   ├── generate_data.py       # Synthetic data generation
│   ├── prepare_data.py        # Cleaning and quality checks
│   ├── pipeline_utils.py      # Shared paths and JSON utilities
│   ├── train.py               # Training and threshold selection
│   ├── evaluate.py            # Held-out test evaluation
│   ├── register.py            # Registration gate and promotion
│   ├── api.py                 # FastAPI inference service
│   ├── monitor_drift.py       # Z-score drift monitoring
│   └── rollback.py            # Restore a registered model
├── data/
│   ├── raw.csv
│   ├── processed.csv
│   └── splits/                # Train, validation, and test splits
├── models/                    # Candidate and versioned model files
├── registry/                  # Candidate, metadata, and active-model state
├── reports/                   # Evaluation metrics
├── logs/                      # Prediction JSON lines
└── README.md
```

## Technologies

| Technology | Purpose |
|---|---|
| Python 3.10+ | Runtime |
| Pandas / NumPy | Data processing |
| Scikit-learn | Preprocessing and classification |
| Joblib | Model serialization |
| FastAPI / Pydantic | API and request validation |
| Uvicorn | ASGI server |

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/hicham-xr/mlops-lab-01.git
cd mlops-lab-01
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv venv_mlops
venv_mlops\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv venv_mlops
source venv_mlops/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install pandas numpy scikit-learn joblib fastapi pydantic "uvicorn[standard]"
```

## Run the Pipeline

Run the following commands from the repository root:

```bash
# 1. Generate 1,200 synthetic customers (seed: 42)
python src/generate_data.py

# 2. Clean data and save train-reference statistics
python src/prepare_data.py

# 3. Train the candidate and tune the threshold on validation data
python src/train.py --version v1 --seed 42

# 4. Evaluate the candidate on the held-out test set
python src/evaluate.py

# 5. Register it if F1 >= 0.70 and it beats the baseline
python src/register.py --gate-f1 0.70
```

The split is approximately:

- 60% training
- 15% validation
- 25% test

Key outputs:

- `data/raw.csv` - generated source data
- `data/processed.csv` - cleaned data
- `data/splits/*.csv` - train, validation, and test splits
- `models/candidate.joblib` - candidate model
- `registry/candidate.json` - candidate metadata
- `reports/metrics.json` - test metrics
- `registry/metadata.json` - registered model history
- `registry/current_model.txt` - active model filename

## Reproduce the Pipeline with DVC

The pipeline stages are defined in `dvc.yaml`, and `dvc.lock` records the
parameters and dependencies used for the last run.

Install DVC if it is not already available:

```bash
python -m pip install dvc

## Serve Predictions

Start the API after at least one model has been accepted:

```bash
uvicorn src.api:app --reload
```

Open the interactive documentation at:

```text
http://127.0.0.1:8000/docs
```

### API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Verify API and active-model status |
| `/predict` | POST | Return a churn prediction and probability |

Example request:

```json
{
  "tenure_months": 24,
  "num_complaints": 2,
  "avg_session_minutes": 30.5,
  "plan_type": "basic",
  "region": "EU"
}
```

Example:

```bash
curl.exe -X POST "http://127.0.0.1:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"tenure_months\":24,\"num_complaints\":2,\"avg_session_minutes\":30.5,\"plan_type\":\"basic\",\"region\":\"EU\"}"
```

The API creates a `request_id` when one is not supplied and also returns it in the `X-Request-ID` response header. Each prediction is appended to `logs/predictions.log` as one JSON object per line.

## Monitor Data Drift

After sending prediction requests, check the recent production input distributions:

```bash
python src/monitor_drift.py
```

The monitor compares the average of the last 200 numerical inputs with training-reference statistics using:

```text
z = |mean_production - mean_training| / std_training
```

A feature is reported as drifted when `z >= 2.0`. To analyze another window or threshold, edit the defaults in `src/monitor_drift.py`.

## Roll Back a Model

Restore the model registered immediately before the current one:

```bash
python src/rollback.py
```

Or restore a specific accepted model:

```bash
python src/rollback.py --target churn_model_<run-id>.joblib
```

Rollback synchronizes the active model file, `registry/current_model.txt`, `registry/current_model.json`, and training-reference statistics.
