"""Full diagnostic suite for the demand forecasting system."""
import requests
import json
import numpy as np

BASE = "http://127.0.0.1:8000"

def test_forecast():
    print("=== FORECAST DIAGNOSTIC ===")
    try:
        r = requests.post(f"{BASE}/forecast", json={"item_id": "FOODS_1_001", "store_id": "CA_1", "horizon": 28}, timeout=60)
        if r.status_code != 200:
            print(f"ERROR: status {r.status_code}: {r.text[:500]}")
            return
        data = r.json()
        predicted = data.get("predicted", [])
        if not predicted and data.get("points"):
            predicted = [p["predicted"] for p in data["points"]]
        if predicted:
            std_dev = np.std(predicted)
            print(f"Std dev: {std_dev:.4f}")
            print(f"Min: {min(predicted):.4f} Max: {max(predicted):.4f}")
            print(f"First 7 values: {[round(v,2) for v in predicted[:7]]}")
            print(f"VERDICT: {'OK - has variation' if std_dev > 0.05 else 'FLAT - BROKEN'}")
        else:
            print(f"ERROR: No predicted values. Keys: {list(data.keys())}")
    except Exception as e:
        print(f"FAILED: {e}")

def test_inventory():
    print("\n=== INVENTORY DIAGNOSTIC ===")
    try:
        r = requests.get(f"{BASE}/inventory/alerts", timeout=60)
        if r.status_code != 200:
            print(f"ERROR: status {r.status_code}: {r.text[:500]}")
            return
        data = r.json()
        alerts = data.get("alerts", [])
        for a in alerts[:5]:
            print(f"  {a['item_id']}: stock={a['current_stock']:.3f}, demand={a['expected_demand']:.3f}, sev={a['severity']:.3f}")
        stocks = [a["current_stock"] for a in alerts]
        if stocks:
            zero_count = sum(1 for s in stocks if s == 0.0)
            print(f"Total alerts: {len(alerts)}")
            print(f"Min stock: {min(stocks):.3f}, Max: {max(stocks):.3f}, Mean: {sum(stocks)/len(stocks):.3f}")
            print(f"Zero stock count: {zero_count}")
            risk_types = set(a["risk_type"] for a in alerts)
            print(f"Risk types: {risk_types}")
            print(f"VERDICT: {'OK' if zero_count == 0 and len(risk_types) > 1 else 'NEEDS ATTENTION'}")
        else:
            print("No alerts returned")
    except Exception as e:
        print(f"FAILED: {e}")

def test_dashboard():
    print("\n=== DASHBOARD DIAGNOSTIC ===")
    try:
        r = requests.get(f"{BASE}/dashboard/summary", timeout=60)
        if r.status_code != 200:
            print(f"ERROR: status {r.status_code}: {r.text[:500]}")
            return
        data = r.json()
        print(f"total_predicted_units: {data.get('total_predicted_units', 'MISSING')}")
        print(f"winners count: {len(data.get('winners', []))}")
        print(f"risk_count: {data.get('risk_count', 'MISSING')}")
        print(f"category dist: {data.get('category_distribution', 'MISSING')}")
        print(f"update_date: {data.get('update_date', 'MISSING')}")
        issues = []
        if not data.get("winners"):
            issues.append("No winners")
        if not data.get("category_distribution"):
            issues.append("No category distribution")
        if data.get("risk_count") == 0:
            issues.append("risk_count is 0")
        print(f"VERDICT: {'OK' if not issues else 'FAIL: ' + ', '.join(issues)}")
    except Exception as e:
        print(f"FAILED: {e}")

def test_drivers():
    print("\n=== DRIVERS DIAGNOSTIC ===")
    try:
        r = requests.get(f"{BASE}/drivers/FOODS_1_001?store_id=CA_1", timeout=60)
        if r.status_code != 200:
            print(f"ERROR: status {r.status_code}: {r.text[:500]}")
            return
        data = r.json()
        drivers = data.get("drivers", [])
        print(f"Driver count: {len(drivers)}")
        for d in drivers[:5]:
            print(f"  {d['feature']}: shap={d.get('shap_value', d.get('value', 0)):.4f} ({d.get('direction', '?')})")
        if len(drivers) >= 5:
            directions = set(d.get("direction") for d in drivers)
            print(f"Directions: {directions}")
            print(f"VERDICT: {'OK' if len(directions) > 1 else 'NEEDS MIX'}")
        else:
            print(f"VERDICT: FAIL - only {len(drivers)} drivers")
    except Exception as e:
        print(f"FAILED: {e}")

def test_agent_chat():
    print("\n=== AGENT CHAT DIAGNOSTIC ===")
    try:
        r = requests.post(f"{BASE}/agent-chat", json={"question": "why is demand changing for FOODS_1_001?", "item_id": "FOODS_1_001", "store_id": "CA_1"}, timeout=60)
        if r.status_code != 200:
            print(f"ERROR: status {r.status_code}: {r.text[:500]}")
            return
        data = r.json()
        answer = data.get("answer", "")
        print(f"Answer length: {len(answer)} chars")
        print(f"Agent: {data.get('agent', data.get('agent_used', 'MISSING'))}")
        print(f"Preview: {answer[:150]}...")
        print(f"VERDICT: {'OK' if len(answer) > 100 else 'FAIL - too short'}")
    except Exception as e:
        print(f"FAILED: {e}")

def test_cold_start():
    print("\n=== COLD START DIAGNOSTIC ===")
    try:
        payload = {
            "product_attributes": {"cat_id": "FOODS", "dept_id": "FOODS_1", "store_id": "CA_1", "state_id": "CA", "price_tier": "mid"},
        }
        r = requests.post(f"{BASE}/cold-start", json=payload, timeout=60)
        if r.status_code != 200:
            print(f"ERROR: status {r.status_code}: {r.text[:500]}")
            return
        data = r.json()
        print(f"Estimate: {data.get('estimate', 'MISSING')}")
        print(f"Confidence: {data.get('confidence_range', 'MISSING')}")
        print(f"Explanation length: {len(data.get('explanation', ''))}")
        print(f"VERDICT: {'OK' if data.get('estimate', 0) > 0 else 'FAIL'}")
    except Exception as e:
        print(f"FAILED: {e}")

if __name__ == "__main__":
    test_forecast()
    test_inventory()
    test_dashboard()
    test_drivers()
    test_agent_chat()
    test_cold_start()
    print("\n=== ALL DIAGNOSTICS COMPLETE ===")
