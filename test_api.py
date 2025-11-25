import requests
import pandas as pd
import json

API_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    response = requests.get(f"{API_URL}/health")
    print("Health check:", response.json())
    assert response.status_code == 200

def test_single_prediction():
    """Test single transaction prediction"""
    # Load a sample from your test data
    df = pd.read_csv("data/processed/test.csv")
    sample = df.drop("Class", axis=1).iloc[0].to_dict()
    
    response = requests.post(f"{API_URL}/predict", json=sample)
    print("\nSingle prediction:")
    print(json.dumps(response.json(), indent=2))
    assert response.status_code == 200

def test_batch_prediction():
    """Test batch predictions"""
    df = pd.read_csv("data/processed/test.csv")
    samples = df.drop("Class", axis=1).head(5).to_dict('records')
    
    response = requests.post(f"{API_URL}/predict_batch", json=samples)
    print("\nBatch prediction:")
    result = response.json()
    print(json.dumps(result['summary'], indent=2))
    print(f"First prediction: {result['predictions'][0]}")
    assert response.status_code == 200

def test_error_handling():
    """Test error handling with invalid input"""
    invalid_data = {"V1": "invalid"}
    response = requests.post(f"{API_URL}/predict", json=invalid_data)
    print("\nError handling test:")
    print(f"Status: {response.status_code}")
    assert response.status_code == 422  # Validation error

if __name__ == "__main__":
    print("Testing Fraud Detection API...")
    try:
        test_health()
        test_single_prediction()
        test_batch_prediction()
        test_error_handling()
        print("\n✔ All tests passed!")
    except Exception as e:
        print(f"\n✗ Test failed: {e}")