import pandas as pd
import joblib
import logging

logging.basicConfig(level=logging.INFO, format="[INFO] %(message)s")

def load_model():
    model_path = "models/xgb_fraud_model.pkl"
    logging.info(f"Loading model from {model_path}")
    return joblib.load(model_path)

def predict(model, input_csv):
    df = pd.read_csv(input_csv)
    X = df.drop("Class", axis=1, errors='ignore')  # drop Class if exists
    preds = model.predict(X)
    preds_proba = model.predict_proba(X)[:,1]

    df["predicted_class"] = preds
    df["predicted_proba"] = preds_proba

    output_path = "artifacts/predictions.csv"
    df.to_csv(output_path, index=False)
    logging.info(f"Predictions saved to {output_path}")

def main():
    model = load_model()
    # Example: predicting on test set
    predict(model, "data/processed/test.csv")
    logging.info("Prediction complete ✔")

if __name__ == "__main__":
    main()
