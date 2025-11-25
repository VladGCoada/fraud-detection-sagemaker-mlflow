This project is an end-to-end automated machine learning pipeline for credit card fraud detection.
It covers the entire ML lifecycle:

Data ingestion

Data validation

Feature processing / feature store

Model training

Evaluation + metrics

Experiment tracking (MLflow)

Deployment (FastAPI placeholder)

Monitoring & dashboarding (Streamlit)

Orchestration (Airflow DAG)

CI/CD (GitHub Actions)
Python

Airflow — workflow orchestration

MLflow — experiment tracking & model registry

scikit-learn / XGBoost — model training

pandas — data processing

FastAPI — model inference API

Streamlit — monitoring dashboard

GitHub Actions — CI/CD

Parquet / SQLite — local feature store
MERMAID
flowchart TD
  RawData --> Ingest[Ingest Task]
  Ingest --> Validate[Validate Schema]
  Validate --> Features[Feature Store (parquet + sqlite)]
  Features --> Train[Train (MLflow)]
  Train --> Evaluate[Evaluate + ROC]
  Evaluate --> Register[MLflow Registry]
  Register --> Deploy[FastAPI / API]
  Deploy --> Dashboard[Streamlit UI]

Create `docs/architecture.md` with narrative and run commands.

---

## How to wire these into Airflow
- `ingest_task()` → copies raw file to data_lake/raw
- `validate_task()` → validate & writes validated CSV in processed
- `features_task()` → reads validated, creates features, writes parquet to feature store
- `train_task()` → runs `train_from_features.py` (or call function)
- `evaluate_task()` → runs eval + ROC plot
- `register_model_task()` → register model in MLflow registry

Your `airflow/dags/fraud_pipeline_dag.py` already calls PythonOperator to these callables.

---

## Commands you'll run locally (order)

1. Activate venv:
```powershell
.\.venv\Scripts\Activate.ps1
ipeline Overview
1. Ingestion (Airflow Task 1)

Loads raw CSV credit card transactions → stores them into data/raw/.

2. Data Validation (Airflow Task 2)

Checks:

column schema

NANs

class distribution

Produces validation_report.json.

3. Feature Store

Saves processed features into:

feature_store/features.parquet

feature_store/metadata.sqlite

This simulates a production feature store but using zero-cost tools.

4. Model Training

Trains an XGBoost classifier

Logs parameters + metrics to MLflow

Saves model in /models.

5. Evaluation

AUC, precision/recall, F1

Saves ROC curve into artifacts/roc_curve.png

6. Deployment (API)

A small FastAPI service exposes:

POST /predict


which returns fraud probability.

7. Monitoring (Dashboard)

A Streamlit dashboard shows:

Latest model metrics

Confusion matrix

ROC curve

8. CI/CD

GitHub Actions:

run tests

run linting

verify pipeline scripts

prevent breaking merges
