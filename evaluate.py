import pandas as pd
import joblib
import mlflow
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import logging
import json
import os

logging.basicConfig(level=logging.INFO, format="[INFO] %(message)s")

def load_data():
    df = pd.read_csv("data/processed/test.csv")
    logging.info(f"Loaded test data: {df.shape}")
    return df

def load_model():
    model = joblib.load("models/xgb_fraud_model.pkl")
    logging.info("Model loaded.")
    return model

def evaluate(model, df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    preds = model.predict(X)
    proba = model.predict_proba(X)[:,1]

    auc = roc_auc_score(y, proba)
    report = classification_report(y, preds, output_dict=True)
    cm = confusion_matrix(y, preds).tolist()

    logging.info(f"Test AUC: {auc:.4f}")

    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/test_metrics.json", "w") as f:
        json.dump({"auc": auc, "report": report, "cm": cm}, f, indent=4)

    return auc, report, cm

def main():
    mlflow.set_experiment("fraud_detection_xgb_eval")

    with mlflow.start_run():
        df = load_data()
        model = load_model()

        auc, report, cm = evaluate(model, df)

        mlflow.log_metric("test_auc", auc)
        mlflow.log_artifact("artifacts/test_metrics.json")

        logging.info("Evaluation logged to MLflow ✔")

if __name__ == "__main__":
    main()
