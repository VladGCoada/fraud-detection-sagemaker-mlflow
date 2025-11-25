import requests
import pandas as pd
import json

API_URL = "http://localhost:8000"

print("=" * 60)
print("Quick API Test")
print("=" * 60)

# Test 1: Health check
print("\n1. Testing /health endpoint...")
try:
    response = requests.get(f"{API_URL}/health")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    print("   Make sure API is running: python api.py")
    exit(1)

# Test 2: Root endpoint
print("\n2. Testing / endpoint...")
response = requests.get(f"{API_URL}/")
print(f"   Status: {response.status_code}")
print(f"   Response: {response.json()}")

# Test 3: Single prediction
print("\n3. Testing /predict endpoint with real data...")
try:
    # Load actual test data
    df = pd.read_csv("data/processed/test.csv")
    sample = df.drop("Class", axis=1).iloc[0].to_dict()
    actual_class = df.iloc[0]["Class"]
    
    print(f"   Sending transaction with {len(sample)} features")
    print(f"   Actual fraud label: {actual_class}")
    
    response = requests.post(f"{API_URL}/predict", json=sample)
    
    if response.status_code == 200:
        result = response.json()
        print(f"   ✔ Prediction successful!")
        print(f"   Fraud Probability: {result['fraud_probability']:.4f}")
        print(f"   Prediction: {result['prediction']} ({'FRAUD' if result['prediction'] == 1 else 'LEGITIMATE'})")
        print(f"   Risk Level: {result['risk_level']}")
    else:
        print(f"   ✗ Error {response.status_code}")
        print(f"   {response.text}")
        
except Exception as e:
    print(f"   ✗ Error: {e}")

# Test 4: Batch prediction
print("\n4. Testing /predict_batch endpoint...")
try:
    samples = df.drop("Class", axis=1).head(10).to_dict('records')
    
    response = requests.post(f"{API_URL}/predict_batch", json=samples)
    
    if response.status_code == 200:
        result = response.json()
        print(f"   ✔ Batch prediction successful!")
        print(f"   Summary:")
        for key, value in result['summary'].items():
            print(f"      {key}: {value}")
    else:
        print(f"   ✗ Error {response.status_code}")
        
except Exception as e:
    print(f"   ✗ Error: {e}")

print("\n" + "=" * 60)
print("✔ API Testing Complete!")
print("=" * 60)
print("\nNext: Visit http://localhost:8000/docs for interactive API documentation")