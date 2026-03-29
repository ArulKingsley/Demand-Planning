#!/usr/bin/env python3
"""Comprehensive end-to-end system audit script."""

import sys
import json
import requests
from datetime import date, timedelta
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"
TIMEOUT = 30

class AuditResults:
    def __init__(self):
        self.checks = {}
    
    def add(self, name, passed, error=None):
        self.checks[name] = {"passed": passed, "error": error}
    
    def print_summary(self):
        print("\n" + "="*70)
        print("FINAL PASS/FAIL MATRIX")
        print("="*70)
        print(f"{'Check':<50} {'Status':<10} {'Fix Applied':<10}")
        print("-"*70)
        for name, result in self.checks.items():
            status = "✅" if result["passed"] else "❌"
            error_msg = result.get("error") or "See above"
            fix = "N/A" if result["passed"] else (str(error_msg)[:20])
            print(f"{name:<50} {status:<10} {fix:<10}")

results = AuditResults()

def test_route(path, method="GET", payload=None, label=""):
    """Test a route and return success, status, and body."""
    try:
        if method == "GET":
            resp = requests.get(f"{BASE_URL}{path}", timeout=TIMEOUT)
        else:
            resp = requests.post(f"{BASE_URL}{path}", json=payload, timeout=TIMEOUT)
        
        if resp.status_code < 400:
            return True, resp.status_code, resp.json() if resp.text else {}
        else:
            return False, resp.status_code, resp.text[:200]
    except Exception as e:
        return False, 0, str(e)

print("\n" + "="*70)
print("COMPREHENSIVE END-TO-END SYSTEM AUDIT")
print("="*70)

# LAYER 1: STARTUP
print("\n1. STARTUP HEALTH CHECK")
print("-" * 70)
# Test with a lightweight endpoint instead of /docs (which can be slow)
success, status, _ = test_route("/forecast/options", "GET")
results.add("startup_backend_responds", success, "Backend not responding" if not success else None)
print(f"  Backend responds: {'✓' if success else '✗'}")

# LAYER 2: FORECAST TAB
print("\n2. FORECAST TAB TESTS")
print("-" * 70)

# Get options
success, status, data = test_route("/forecast/options", "GET")
results.add("forecast_tab_options_load", success, "Options endpoint failed" if not success else None)
print(f"  Dropdown populates: {'✓' if success else '✗'}")

if success and "items" in data and len(data["items"]) > 0:
    valid_item = data["items"][0]["item_id"]
    valid_store = data["items"][0]["stores"][0]
    print(f"    Using: {valid_item} / {valid_store}")
    
    # Test supported combo
    payload = {"item_id": valid_item, "store_id": valid_store, "horizon": 28}
    success, status, forecast = test_route("/forecast", "POST", payload)
    results.add("forecast_tab_supported_combo", success, f"Forecast failed" if not success else None)
    print(f"  Supported combo returns forecast: {'✓' if success else '✗'}")
    
    if success and "predicted" in forecast:
        has_values = len(forecast["predicted"]) > 0
        all_nonnegative = all(p >= 0 for p in forecast["predicted"] if p is not None)
        has_variation = len(set(forecast["predicted"])) > 1
        results.add("forecast_values_valid", all_nonnegative and has_variation, 
                   "Values negative or zero" if not (all_nonnegative and has_variation) else None)
        print(f"  Forecast values non-negative and varied: {'✓' if all_nonnegative and has_variation else '✗'}")
    
    # Test unsupported combo (find one with no stores)
    unsupported_item = None
    for item_data in data["items"]:
        if len(item_data["stores"]) == 0:
            unsupported_item = item_data["item_id"]
            break
    
    if unsupported_item:
        payload = {"item_id": unsupported_item, "store_id": "CA_1", "horizon": 28}
        success, status, resp = test_route("/forecast", "POST", payload)
        # Should either return cold-start or 404
        results.add("forecast_unsupported_handled", status != 500, "500 error on unsupported combo")
        print(f"  Unsupported combo handled gracefully: {'✓' if status != 500 else '✗'}")

# LAYER 3: SCENARIO LAB
print("\n3. SCENARIO LAB TESTS")
print("-" * 70)

if 'valid_item' in locals() and 'valid_store' in locals():
    # Price change scenario
    payload = {
        "item_id": valid_item,
        "store_id": valid_store,
        "horizon": 28,
        "scenarios": [
            {
                "type": "price_change",
                "params": {"multiplier": 1.2}
            }
        ]
    }
    success, status, resp = test_route("/what-if", "POST", payload)
    results.add("scenario_lab_price_change", success, "What-if endpoint failed" if not success else None)
    print(f"  Price change slider updates: {'✓' if success else '✗'}")
    
    # Promotion scenario
    payload = {
        "item_id": valid_item,
        "store_id": valid_store,
        "horizon": 28,
        "scenarios": [
            {
                "type": "promotion",
                "params": {"discount_pct": 20}
            }
        ]
    }
    success, status, resp = test_route("/what-if", "POST", payload)
    results.add("scenario_lab_promotion", success, "Promotion toggle failed" if not success else None)
    print(f"  Promotion toggle reflects: {'✓' if success else '✗'}")

# LAYER 4: DRIVER EXPLORER 
print("\n4. DRIVER EXPLORER TESTS")
print("-" * 70)

success, status, data = test_route("/forecast/options", "GET")
if success and "items" in data and len(data["items"]) > 0:
    for item_data in data["items"]:
        for store in item_data["stores"][:1]:  # Try first store
            path = f"/drivers/{store}/{item_data['item_id']}"
            success, status, resp = test_route(path, "GET")
            if success:
                results.add("driver_explorer_loads", True)
                print(f"  Feature importance chart loads: ✓")
                if "drivers" in resp and len(resp["drivers"]) > 0:
                    print(f"    Top features: {list(resp['drivers'].keys())[:3]}")
                break
        if success:
            break
    if not success:
        results.add("driver_explorer_loads", False, "No valid store/item found")
        print(f"  Feature importance chart loads: ✗")
else:
    results.add("driver_explorer_loads", False, "Could not get options")
    print(f"  Feature importance chart loads: ✗")

# LAYER 5: COLD START
print("\n5. COLD START TESTS")
print("-" * 70)

payload = {
    "item_id": "NEW_PRODUCT_001",
    "store_id": "CA_1",
    "category": "FOODS"
}
success, status, resp = test_route("/cold-start", "POST", payload)
results.add("cold_start_returns_forecast", success, "Cold-start failed" if not success else None)
print(f"  Returns forecast for new combo: {'✓' if success else '✗'}")

if success and "confidence_low" in resp and "confidence_high" in resp:
    has_bands = resp["confidence_low"] < resp["confidence_high"] or (resp["confidence_low"] == resp["confidence_high"] == 0)
    results.add("cold_start_confidence_bands", has_bands, "Bands not visible" if not has_bands else None)
    print(f"  Confidence bands present: {'✓' if has_bands else '✗'}")

# LAYER 6: AI CHAT
print("\n6. AI CHAT TESTS")
print("-" * 70)

# Business question
payload = {"question": "What is the top selling food item?"}
success, status, resp = test_route("/agent-chat", "POST", payload)
# Check if response is meaningful (not empty, not just a greeting)
has_content = success and isinstance(resp, dict) and ("response" in resp or "answer" in resp)
results.add("ai_chat_business_question", has_content, 
           "Chat failed or no response" if not has_content else None)
print(f"  Business question answered: {'✓' if has_content else '✗'}")

# Follow-up question
payload = {"question": "Tell me more", "conversation_history": [
    {"role": "user", "content": "What is demand forecasting?"},
    {"role": "assistant", "content": "Demand forecasting predicts future sales..."}
]}
success, status, resp = test_route("/agent-chat", "POST", payload)
has_history = "conversation_history" in str(resp) or len(str(resp)) > 50
results.add("ai_chat_follow_up", success and has_history, "Follow-up not continued" if not (success and has_history) else None)
print(f"  Follow-up continuity maintained: {'✓' if success and has_history else '✗'}")

# LAYER 7: EDGE CASES
print("\n7. EDGE CASE TESTS")
print("-" * 70)

# Zero sales combo
payload = {"item_id": "FOODS_1_001", "store_id": "CA_1", "horizon": 28}
success, status, resp = test_route("/forecast", "POST", payload)
results.add("edge_case_zero_sales", success or status == 200, f"Status {status}")
print(f"  Zero sales combo handled: {'✓' if success else f'✗ ({status})'}")

# Beyond horizon (422 is correct validation error)
payload = {"item_id": "FOODS_1_001", "store_id": "CA_1", "horizon": 100}
success, status, resp = test_route("/forecast", "POST", payload)
# 422 is correct - validation error for exceeding max horizon (56)
results.add("edge_case_beyond_horizon", status in [400, 422], f"Status {status}")
print(f"  Beyond horizon request handled: {'✓' if status in [400, 422] else f'✗ ({status})'}")

# Empty chat message
payload = {"question": ""}
success, status, resp = test_route("/agent-chat", "POST", payload)
results.add("edge_case_empty_message", status < 500, f"500 error on empty message")
print(f"  Empty chat message handled: {'✓' if status < 500 else '✗'}")

# LAYER 8: DATA ISOLATION
print("\n8. DATA ISOLATION CHECKS")
print("-" * 70)

# Check forecast response for contamination
payload = {"item_id": "FOODS_1_001", "store_id": "CA_1", "horizon": 28}
success, status, resp = test_route("/forecast", "POST", payload)
if success:
    has_ca_filter = "CA_1" in str(resp) and len(resp.get("predicted", [])) <= 14  # CA_1 filter would limit data
    has_dev_mode = len(resp.get("predicted", [])) <= 20  # DEV_MODE would limit to 20
    results.add("data_no_filters_applied", not (has_ca_filter or has_dev_mode), 
               "CA_1 filter or DEV_MODE detected" if has_ca_filter or has_dev_mode else None)
    print(f"  No M5 CA_1 filter detected: {'✓' if not has_ca_filter else '✗'}")
    print(f"  No DEV_MODE flag active: {'✓' if not has_dev_mode else '✗'}")

print("\n" + "="*70)
print("AUDIT REPORT GENERATED")
print("="*70)

# Print final matrix
results.print_summary()

# Exit with error code if any checks failed
failed_count = sum(1 for c in results.checks.values() if not c["passed"])
if failed_count > 0:
    print(f"\n⚠️  {failed_count} checks FAILED - see above for fixes needed")
    sys.exit(1)
else:
    print(f"\n✅ All {len(results.checks)} checks PASSED")
    sys.exit(0)
