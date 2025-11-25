import pandas as pd
import joblib
import logging
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier
import os

logging.basicConfig(
    level=logging.INFO,
    format="[INFO] %(message)s"
)

def load_data():
    logging.info("Loading processed train/val data...")
    train_path = "data/processed/train.csv"
    val_path = "data/processed/val.csv"

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    logging.info(f"Train shape: {train_df.shape}")
    logging.info(f"Val shape:   {val_df.shape}")

    return train_df, val_df

def split_xy(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]
    return X, y

def train_model(X_train, y_train):
    logging.info("Training XGBoost model...")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    logging.info("Model training complete ✔")

    return model

def evaluate(model, X_val, y_val):
    logging.info("Evaluating model...")

    preds = model.predict(X_val)
    preds_proba = model.predict_proba(X_val)[:, 1]

    auc = roc_auc_score(y_val, preds_proba)
    logging.info(f"Validation AUC: {auc:.4f}")

    logging.info("Classification report:")
    print(classification_report(y_val, preds))

    return auc


def save_model(model):
    os.makedirs("models", exist_ok=True)
    model_path = "models/xgb_fraud_model.pkl"
    joblib.dump(model, model_path)
    logging.info(f"Model saved to: {model_path}")


def main():
    train_df, val_df = load_data()
    X_train, y_train = split_xy(train_df)
    X_val, y_val = split_xy(val_df)

    model = train_model(X_train, y_train)

    auc = evaluate(model, X_val, y_val)

    save_model(model)

    logging.info("Training pipeline complete ✔")


if __name__ == "__main__":
    main()
