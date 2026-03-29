#!/usr/bin/env python3
import requests
import json

payload = {
    "item_id": "FOODS_1_001",
    "store_id": "CA_1",
    "horizon": 28,
    "scenarios": [
        {
            "type": "price_change",
            "params": {"multiplier": 1.2}
        }
    ]
}

try:
    resp = requests.post(
        "http://127.0.0.1:8000/what-if",
        json=payload,
        timeout=30
    )
    print(f"Status: {resp.status_code}")
    if resp.text:
        print(f"Response:\n{resp.text[:500]}")
except Exception as e:
    print(f"Error: {e}")
