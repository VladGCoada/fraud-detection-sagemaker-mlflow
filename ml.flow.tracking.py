import pandas as pd
import joblib
import mlflow
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, classification_report
import logging

logging.basicConfig(level=logging.INFO, format="[INFO] %(message)s")

def load_data():
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/val.csv")
    return train_df, val_df

def split_xy(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]
    return X, y

def main():
    mlflow.set_experiment("fraud_detection_xgb")
    with mlflow.start_run():
        train_df, val_df = load_data()
        X_train, y_train = split_xy(train_df)
        X_val, y_val = split_xy(val_df)

        model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=-1
        )

        logging.info("Training model with MLflow tracking...")
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        preds_proba = model.predict_proba(X_val)[:,1]

        auc = roc_auc_score(y_val, preds_proba)
        report = classification_report(y_val, preds, output_dict=True)

        # Log parameters, metrics, model
        mlflow.log_param("n_estimators", 300)
        mlflow.log_param("max_depth", 5)
        mlflow.log_metric("val_auc", auc)
        mlflow.sklearn.log_model(model, "model")

        logging.info(f"Validation AUC logged to MLflow: {auc:.4f}")
        logging.info("Run complete ✔")

if __name__ == "__main__":
    main()
