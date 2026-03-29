#!/usr/bin/env python3
"""Quick test of forecast endpoint to see actual error."""

import requests
import json
import time

time.sleep(3)  # Wait for backend

try:
    resp = requests.post(
        "http://127.0.0.1:8000/forecast",
        json={"item_id": "FOODS_1_001", "store_id": "CA_1", "horizon": 28},
        timeout=30
    )
    print(f"Status: {resp.status_code}")
    print(f"Response:\n{json.dumps(resp.json(), indent=2)}")
except Exception as e:
    print(f"Error: {e}")
