# MLOps Lab 01 — From Notebook to Production-Ready System

A complete end-to-end MLOps pipeline for customer churn prediction, covering data preparation, model training, evaluation, versioning, API deployment, drift detection, and model rollback.

## 1. Project Overview

The objective of this project is to transform a machine learning experiment into a reproducible and maintainable system.

The project implements an end-to-end workflow that automates the main stages of the machine learning lifecycle:

- Data generation and preparation
- Data quality validation
- Model training and threshold optimization
- Model evaluation
- Model registration and promotion
- Prediction serving through a REST API
- Prediction logging and data drift monitoring
- Model rollback

## 2. Architecture

```text
              DATA
               |
               v
       Data Generation
               |
               v
       Data Preparation
       & Quality Checks
               |
               v
        Train / Val / Test
               |
               v
         Model Training
               |
               v
        Model Evaluation
               |
               v
       Registration Gate
               |
        +------+------+
        |             |
     Accepted      Rejected
        |
        v
   Model Registry
        |
        v
   FastAPI Serving
        |
        v
     Predictions
        |
        v
   Prediction Logs
        |
        v
   Drift Detection
        |
        v
    Model Rollback
```

## 3. Project Structure

```text
mlops-lab-01/
│
├── src/
│   ├── generate_data.py
│   ├── prepare_data.py
│   ├── pipeline_utils.py
│   ├── train.py
│   ├── evaluate.py
│   ├── register.py
│   ├── api.py
│   ├── drift_check.py
│   └── rollback.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── models/
│   ├── candidate.joblib
│   └── model.joblib
│
├── registry/
│   ├── candidate.json
│   ├── metadata.json
│   ├── current_model.json
│   ├── current_model.txt
│   └── train_stats.json
│
├── reports/
│   └── metrics.json
│
├── logs/
│   └── predictions.log
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 4. Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Scikit-learn | Machine learning and preprocessing |
| Pandas / NumPy | Data manipulation |
| Joblib | Model serialization |
| FastAPI | REST API for predictions |
| Pydantic | Input validation |
| Uvicorn | ASGI server |

## 5. Pipeline Workflow

### Step 1 — Data Generation and Preparation

Generate the dataset, prepare the features, perform data quality checks, and split the data into:

- Training set: 60%
- Validation set: 15%
- Test set: 25%

### Step 2 — Model Training

Train a classification pipeline using:

- `StandardScaler` for numerical features.
- `OneHotEncoder` for categorical features.
- `LogisticRegression` as the classification algorithm.

The validation set is used to optimize the classification threshold.

The trained model is saved as a candidate artifact.

### Step 3 — Model Evaluation

Evaluate the candidate model on the independent test set.

Performance metrics are stored in:

```text
reports/metrics.json
```

### Step 4 — Model Registration

A registration gate determines whether the candidate model can be promoted.

The model must satisfy the configured performance requirements, including the minimum F1-score and baseline comparison.

Accepted models are versioned and registered.

### Step 5 — Model Serving

A FastAPI application exposes endpoints for health checks and churn predictions.

Start the API:

```bash
uvicorn src.api:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Available endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | API health check |
| `/predict` | POST | Generate a churn prediction |

Predictions are recorded in:

```text
logs/predictions.log
```

### Step 6 — Data Drift Detection

The drift monitoring module compares production input statistics with the training reference statistics.

For numerical features, it uses a Z-score-based approach:

\[
Z = \frac{|\mu_{prod}-\mu_{train}|}{\sigma_{train}}
\]

An alert is triggered when the configured threshold is reached.

This provides a basic mechanism for detecting changes in production data.

### Step 7 — Model Rollback

The rollback module allows switching the current model to a previously accepted version.

It synchronizes the model alias, registry metadata, current model reference, and training reference statistics.

This provides a local mechanism for restoring a previous model version.

## 6. Installation and Execution

### Prerequisites

- Python 3.10 or later
- pip
- Git

### Clone the repository

```bash
git clone https://github.com/hicham-xr/mlops-lab-01.git
cd mlops-lab-01
```

### Create a virtual environment

```bash
python -m venv venv_mlops
```

Activate it on Windows:

```bash
venv_mlops\Scripts\activate
```

Activate it on Linux/mac