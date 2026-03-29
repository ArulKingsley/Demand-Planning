#!/usr/bin/env python3
"""Test startup health check with detailed error messages."""

import sys
import time
import json
import requests
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"
TIMEOUT = 5

def test_route(path, method="GET", payload=None):
    """Test a single route and return full response."""
    try:
        if method == "GET":
            resp = requests.get(f"{BASE_URL}{path}", timeout=TIMEOUT)
        else:
            resp = requests.post(f"{BASE_URL}{path}", json=payload, timeout=TIMEOUT)
        
        return {
            "status": resp.status_code,
            "success": resp.status_code < 400,
            "body": resp.text[:500] if resp.status_code != 200 else "OK"
        }
    except Exception as e:
        return {
            "status": "error",
            "success": False,
            "error": str(e)
        }

if __name__ == "__main__":
    print("\n" + "="*70)
    print("DETAILED ROUTE TESTING")
    print("="*70)
    
    routes = [
        ("/forecast/options", "GET", None, "Forecast options"),
        ("/dashboard/metrics", "GET", None, "Dashboard metrics"),
        ("/drivers/1/1", "GET", None, "Driver importance"),
        ("/cold-start", "POST", {"store_id": 1, "item_id": 1, "date": "2024-01-01"}, "Cold start"),
        ("/inventory/alerts", "GET", None, "Inventory alerts"),
        ("/agent-chat", "POST", {"question": "test"}, "Agent chat"),
    ]
    
    for route, method, payload, label in routes:
        result = test_route(route, method, payload)
        print(f"\n{label}: {route}")
        print(f"  Status: {result['status']}")
        print(f"  Success: {'✓' if result['success'] else '✗'}")
        if 'error' in result:
            print(f"  Error: {result['error']}")
        else:
            print(f"  Response: {result['body']}")
    
    print("\n" + "="*70)
