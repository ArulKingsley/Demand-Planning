#!/usr/bin/env python3
"""Test startup health check: verify models load and routes work."""

import sys
import time
import json
import requests
from pathlib import Path

BASE_URL = "http://localhost:8000"
TIMEOUT = 5

def test_api_connectivity():
    """Test if API is responding."""
    try:
        resp = requests.get(f"{BASE_URL}/docs", timeout=TIMEOUT)
        return resp.status_code == 200
    except Exception as e:
        print(f"Connection error: {e}")
        return False

def test_routes():
    """Test all major routes are registered."""
    routes = [
        ("/forecast/options", "GET", None),
        ("/dashboard/metrics", "GET", None),
        ("/drivers/{store_id}/{item_id}", "GET", None),
        ("/cold-start", "POST", {"store_id": 1, "item_id": 1, "date": "2024-01-01"}),
        ("/inventory/alerts", "GET", None),
        ("/agent-chat", "POST", {"question": "What is demand forecasting?"}),
    ]
    
    results = {}
    for route, method, payload in routes:
        try:
            if method == "GET":
                resp = requests.get(f"{BASE_URL}{route}", timeout=TIMEOUT)
            else:
                resp = requests.post(f"{BASE_URL}{route}", json=payload, timeout=TIMEOUT)
            
            results[route] = {
                "status": "✓" if resp.status_code < 400 else f"✗ {resp.status_code}",
                "code": resp.status_code
            }
        except Exception as e:
            results[route] = {"status": f"✗ Error", "error": str(e)}
    
    return results

def test_model_artifacts():
    """Check if model artifacts exist."""
    models_dir = Path("models")
    expected = [
        "m5_lgbm_model.pkl",
        "lgbm_quantile_low.joblib",
        "lgbm_quantile_high.joblib",
        "m5_xgb_model.pkl",
        "lgbm_model.pkl",
        "xgb_model.pkl"
    ]
    
    results = {}
    for model in expected:
        model_path = models_dir / model
        results[model] = "✓" if model_path.exists() else "✗ Missing"
    
    return results

if __name__ == "__main__":
    print("\n" + "="*60)
    print("LAYER 1: STARTUP HEALTH CHECK")
    print("="*60)
    
    print("\n1. Testing API Connectivity...")
    if test_api_connectivity():
        print("   ✓ Backend is responding on port 8000")
    else:
        print("   ✗ Backend not responding - waiting and retrying...")
        time.sleep(2)
        if test_api_connectivity():
            print("   ✓ Backend now responding")
        else:
            print("   ✗ Backend failed to respond")
    
    print("\n2. Model Artifacts Check...")
    artifacts = test_model_artifacts()
    for model, status in artifacts.items():
        print(f"   {status} {model}")
    
    print("\n3. API Routes Registration Check...")
    print("   (Testing sample routes - if backend is up)")
    
    # Give backend a moment to fully start
    time.sleep(1)
    
    if test_api_connectivity():
        routes = test_routes()
        for route, result in routes.items():
            print(f"   {result['status']} {route}")
    else:
        print("   ✗ Backend not available for testing")
    
    print("\n" + "="*60)
