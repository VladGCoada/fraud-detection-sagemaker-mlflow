# preprocess.py
# -----------------------------------------
# This script:
# 1) Loads creditcard.csv
# 2) Handles scaling for 'Amount'
# 3) Splits into train/val/test (stratified)
# 4) Saves processed CSVs into data/processed
# -----------------------------------------

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import joblib

def load_raw_data(path):
    print(f"[INFO] Loading data from: {path}")
    df = pd.read_csv(path)
    print(f"[INFO] Data shape: {df.shape}")
    return df

def preprocess(df):
    print("[INFO] Starting preprocessing...")

    # Separate features/target
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Scale the 'Amount' column (robust to outliers)
    scaler = RobustScaler()
    X["Amount"] = scaler.fit_transform(X[["Amount"]])

    print("[INFO] Scaling complete. Saving scaler...")
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(scaler, "artifacts/amount_scaler.pkl")

    # Create splits: train, val, test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    print("[INFO] Splits created:")
    print(" Train:", X_train.shape)
    print(" Val:  ", X_val.shape)
    print(" Test: ", X_test.shape)

    return X_train, X_val, X_test, y_train, y_val, y_test

def save_splits(X_train, X_val, X_test, y_train, y_val, y_test):
    os.makedirs("data/processed", exist_ok=True)

    train = pd.concat([X_train, y_train], axis=1)
    val   = pd.concat([X_val, y_val], axis=1)
    test  = pd.concat([X_test, y_test], axis=1)

    train.to_csv("data/processed/train.csv", index=False)
    val.to_csv("data/processed/val.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)

    print("[INFO] Saved processed files to data/processed/")
    print(" train.csv")
    print(" val.csv")
    print(" test.csv")

if __name__ == "__main__":
    RAW_PATH = r"C:\projects\fraud-detection-sagemaker-mlflow\data_src_notebooks\creditcarddata.csv"

    df = load_raw_data(RAW_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocess(df)
    save_splits(X_train, X_val, X_test, y_train, y_val, y_test)
    print("[INFO] Preprocessing complete ✔")
