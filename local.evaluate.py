import pandas as pd
import joblib
import logging
import json
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

logging.basicConfig(level=logging.INFO, format="[INFO] %(message)s")

def load_data():
    test_path = "data/processed/test.csv"
    logging.info(f"Loading test data from {test_path}")
    df = pd.read_csv(test_path)
    logging.info(f"Test shape: {df.shape}")
    return df

def load_model():
    model_path = "models/xgb_fraud_model.pkl"
    logging.info(f"Loading model from {model_path}")
    model = joblib.load(model_path)
    return model

def evaluate(model, df):
    X_test = df.drop("Class", axis=1)
    y_test = df["Class"]

    preds = model.predict(X_test)
    preds_proba = model.predict_proba(X_test)[:,1]

    auc = roc_auc_score(y_test, preds_proba)
    report = classification_report(y_test, preds, output_dict=True)
    cm = confusion_matrix(y_test, preds).tolist()

    logging.info(f"Test AUC: {auc:.4f}")
    logging.info("Classification report:")
    logging.info(classification_report(y_test, preds))
    logging.info(f"Confusion matrix:\n{cm}")

    # Save metrics
    metrics = {"auc": auc, "classification_report": report, "confusion_matrix": cm}
    with open("artifacts/test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    logging.info("Saved test metrics to artifacts/test_metrics.json")

def main():
    df = load_data()
    model = load_model()
    evaluate(model, df)
    logging.info("Evaluation complete ✔")

if __name__ == "__main__":
    main()
