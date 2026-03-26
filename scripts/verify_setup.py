"""Verification script for demand forecasting system."""

import os
import polars as pl
import pandas as pd
from datetime import date
from pathlib import Path

from src.data_loader import load_m5
from src.feature_engineer import engineer_features
from src.cold_start import ColdStartEngine

def verify_pipeline():
    print("=== Pipeline Verification ===")
    data_dir = os.getenv("M5_DATA_DIR", "../m5-forecasting-accuracy/data/raw")
    print(f"Loading data from {data_dir}...")
    df = load_m5(data_dir)
    print(f"Data Loaded: {len(df)} rows.")
    
    # Check for units_sold
    if "units_sold" not in df.columns:
        print("FAIL: 'units_sold' column missing!")
    else:
        print("PASS: 'units_sold' column present.")

    # Check feature engineering
    print("Testing feature engineering...")
    sample = df.filter(pl.col("item_id") == df["item_id"][0]).head(100)
    featured = engineer_features(sample)
    print(f"Features: {list(featured.columns)}")
    
    required_features = ["lag_7", "rolling_mean_7", "is_us_holiday", "cpi_index"]
    for rf in required_features:
        if rf not in featured.columns:
            print(f"FAIL: Missing feature {rf}")
        else:
            print(f"PASS: Feature {rf} present.")

def verify_models():
    print("\n=== Model Verification ===")
    models_dir = Path("models")
    if not models_dir.exists():
        print("FAIL: 'models/' directory missing!")
        return

    required_files = [
        "lgbm_model.joblib",
        "lgbm_quantile_low.joblib",
        "lgbm_quantile_high.joblib",
        "feature_columns.json",
        "training_metadata.json"
    ]
    for rf in required_files:
        if not (models_dir / rf).exists():
            print(f"FAIL: Missing {rf}")
        else:
            print(f"PASS: {rf} present.")
            
    prophet_dir = models_dir / "prophet"
    if not prophet_dir.exists() or len(list(prophet_dir.glob("*.json"))) == 0:
        print("FAIL: Prophet models missing!")
    else:
        print(f"PASS: Found {len(list(prophet_dir.glob('*.json')))} Prophet models.")

if __name__ == "__main__":
    verify_pipeline()
    verify_models()
    print("\nVerification Complete.")
