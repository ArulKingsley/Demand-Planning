import json
import os
import urllib.request
import statistics
import polars as pl
from pathlib import Path

print("==============================")
print("USER DATA REQUEST RESULTS")
print("==============================\n")

# 1. Rows in Dataset
try:
    path = "models/feature_store.parquet"
    if not os.path.exists(path):
        target_dir = os.getenv("M5_DATA_DIR", "./data/m5")
        path = f"{target_dir}/sales_train_validation.csv" 
        df = pl.read_csv(path)
    else:
        df = pl.read_parquet(path)
    print(f"1. How many rows in loaded dataset:\nRows: {len(df)}\n")
except Exception as e:
    print(f"1. How many rows in loaded dataset:\nError: {e}\n")

# 2. Features in Model
try:
    f = json.load(open('models/feature_columns.json'))
    print(f"2. How many features in the model:\nFeatures: {len(f)}\n")
except Exception as e:
    print(f"2. How many features in the model:\nError: {e}\n")

# 3. Training Metadata
try:
    print("3. WRMSSE score and training metadata:")
    print(json.dumps(json.load(open('models/training_metadata.json')), indent=2) + "\n")
except Exception as e:
    print(f"3. WRMSSE score and training metadata:\nError: {e}\n")

# 4. Prophet Models Saved
try:
    prophet_dir = "models/prophet"
    if os.path.exists(prophet_dir):
        print(f"4. How many Prophet models saved:\nProphet models: {len(os.listdir(prophet_dir))}\n")
    else:
        print("4. How many Prophet models saved:\nProphet models: 0 (Using Global LightGBM cross-series)\n")
except Exception as e:
    print(f"4. How many Prophet models saved:\nError: {e}\n")

# 5. Hit Dashboard
try:
    req = urllib.request.Request("http://127.0.0.1:8000/dashboard/summary")
    with urllib.request.urlopen(req) as response:
        d = json.loads(response.read().decode())
        print("5. Hit the dashboard and get health score:")
        print(f"Total Predicted Units: {d.get('total_predicted_units', 0)}")
        print(f"Hero Product: {d.get('winners', [{}])[0].get('item_id', 'None')}")
        print(f"Stockout risk count: {d.get('risk_count', 0)}\n")
except Exception as e:
    print(f"5. Hit the dashboard and get health score:\nError: {e}\n")

# 6. Hit Forecast
try:
    data = json.dumps({"item_id":"FOODS_1_001","store_id":"CA_1","horizon":28}).encode('utf-8')
    req = urllib.request.Request("http://127.0.0.1:8000/forecast", data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req) as response:
        d = json.loads(response.read().decode())
        p = d['predicted']
        print("6. Hit forecast and get std dev proof:")
        print(f"Forecast std dev: {statistics.stdev(p):.4f}")
        print(f"Min: {min(p):.3f} Max: {max(p):.3f}\n")
except Exception as e:
    print(f"6. Hit forecast and get std dev proof:\nError: {e}\n")

print("==============================")
