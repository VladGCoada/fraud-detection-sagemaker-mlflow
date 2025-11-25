from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import logging
from typing import List, Dict
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time credit card fraud detection",
    version="1.0.0"
)

# Load model at startup
try:
    model = joblib.load("models/xgb_fraud_model.pkl")
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    raise

class TransactionInput(BaseModel):
    """Single transaction input with all required features"""
    # Adjust these fields based on your actual features
    # Example for typical credit card fraud features:
    V1: float = Field(..., description="PCA feature 1")
    V2: float = Field(..., description="PCA feature 2")
    V3: float = Field(..., description="PCA feature 3")
    V4: float = Field(..., description="PCA feature 4")
    V5: float = Field(..., description="PCA feature 5")
    V6: float = Field(..., description="PCA feature 6")
    V7: float = Field(..., description="PCA feature 7")
    V8: float = Field(..., description="PCA feature 8")
    V9: float = Field(..., description="PCA feature 9")
    V10: float = Field(..., description="PCA feature 10")
    V11: float = Field(..., description="PCA feature 11")
    V12: float = Field(..., description="PCA feature 12")
    V13: float = Field(..., description="PCA feature 13")
    V14: float = Field(..., description="PCA feature 14")
    V15: float = Field(..., description="PCA feature 15")
    V16: float = Field(..., description="PCA feature 16")
    V17: float = Field(..., description="PCA feature 17")
    V18: float = Field(..., description="PCA feature 18")
    V19: float = Field(..., description="PCA feature 19")
    V20: float = Field(..., description="PCA feature 20")
    V21: float = Field(..., description="PCA feature 21")
    V22: float = Field(..., description="PCA feature 22")
    V23: float = Field(..., description="PCA feature 23")
    V24: float = Field(..., description="PCA feature 24")
    V25: float = Field(..., description="PCA feature 25")
    V26: float = Field(..., description="PCA feature 26")
    V27: float = Field(..., description="PCA feature 27")
    V28: float = Field(..., description="PCA feature 28")
    Amount: float = Field(..., description="Transaction amount")
    Time: float = Field(..., description="Time since first transaction")

class PredictionResponse(BaseModel):
    fraud_probability: float
    prediction: int
    risk_level: str
    
class BatchPredictionResponse(BaseModel):
    predictions: List[Dict]
    summary: Dict

@app.get("/")
def root():
    return {
        "message": "Fraud Detection API is running",
        "endpoints": ["/predict", "/predict_batch", "/health"]
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionInput):
    """Predict fraud probability for a single transaction"""
    try:
        # Convert to DataFrame
        df = pd.DataFrame([transaction.dict()])
        
        # Make prediction
        proba = model.predict_proba(df)[0][1]
        pred = int(proba > 0.5)
        
        # Determine risk level
        if proba < 0.3:
            risk_level = "low"
        elif proba < 0.7:
            risk_level = "medium"
        else:
            risk_level = "high"
        
        logger.info(f"Prediction made: fraud_prob={proba:.4f}, pred={pred}")
        
        return PredictionResponse(
            fraud_probability=float(proba),
            prediction=pred,
            risk_level=risk_level
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict_batch", response_model=BatchPredictionResponse)
def predict_batch(transactions: List[TransactionInput]):
    """Predict fraud probability for multiple transactions"""
    try:
        # Convert to DataFrame
        df = pd.DataFrame([t.dict() for t in transactions])
        
        # Make predictions
        probas = model.predict_proba(df)[:, 1]
        preds = (probas > 0.5).astype(int)
        
        # Build response
        predictions = []
        for i, (prob, pred) in enumerate(zip(probas, preds)):
            predictions.append({
                "transaction_id": i,
                "fraud_probability": float(prob),
                "prediction": int(pred),
                "risk_level": "high" if prob > 0.7 else "medium" if prob > 0.3 else "low"
            })
        
        summary = {
            "total_transactions": len(transactions),
            "fraud_detected": int(preds.sum()),
            "avg_fraud_probability": float(probas.mean()),
            "high_risk_count": int((probas > 0.7).sum())
        }
        
        logger.info(f"Batch prediction: {len(transactions)} transactions processed")
        
        return BatchPredictionResponse(
            predictions=predictions,
            summary=summary
        )
    
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
