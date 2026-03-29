#!/usr/bin/env python
"""Diagnose the 34 vs 23 feature mismatch."""

import os
import sys
import json
from pathlib import Path

import polars as pl
import joblib
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.feature_engineer import get_feature_columns
from src.feature_store import FeatureStore

print("=" * 70)
print("DIAGNOSING FEATURE MISMATCH: 34 vs 23")
print("=" * 70)

# 1. Check defined feature columns
feature_cols = get_feature_columns()
print(f"\n1. DEFINED FEATURE COLUMNS (from get_feature_columns()): {len(feature_cols)} features")
print(f"   {feature_cols}")

# 2. Check feature_columns.json
feature_json_path = Path("models/feature_columns.json")
if feature_json_path.exists():
    saved_cols = json.loads(feature_json_path.read_text())
    print(f"\n2. SAVED FEATURE COLUMNS (models/feature_columns.json): {len(saved_cols)} features")
    print(f"   {saved_cols}")
    print(f"   Match with defined? {saved_cols == feature_cols}")
else:
    print(f"\n2. SAVED FEATURE COLUMNS: FILE NOT FOUND")

# 3. Check Feature Store columns
print(f"\n3. FEATURE STORE COLUMNS:")
try:
    store = FeatureStore(store_dir="data/feature_store")
    fs_df = store.load_features()
    if fs_df is not None:
        fs_cols = fs_df.columns
        print(f"   Total columns: {len(fs_cols)}")
        print(f"   All columns: {fs_cols}")
        
        # Check which of the required features are present
        available_features = [f for f in feature_cols if f in fs_cols]
        missing_features = [f for f in feature_cols if f not in fs_cols]
        print(f"   Available required features: {len(available_features)}/{len(feature_cols)}")
        if missing_features:
            print(f"   Missing features: {missing_features}")
    else:
        print("   Feature Store returned None")
except Exception as e:
    print(f"   ERROR loading Feature Store: {e}")

# 4. Check LightGBM model's expected features
print(f"\n4. LIGHTGBM MODEL EXPECTATIONS:")
try:
    lgbm_path = Path("models/lgbm_model.joblib")
    if lgbm_path.exists():
        model = joblib.load(lgbm_path)
        
        # LightGBM stores feature names and counts
        n_features = model.n_features_in_
        print(f"   Model expects: {n_features} features")
        
        # Try to get feature names if available
        if hasattr(model, 'feature_names_'):
            feature_names = model.feature_names_
            print(f"   Feature names in model: {feature_names}")
        elif hasattr(model, 'booster_'):
            booster = model.booster_
            if hasattr(booster, 'feature_names'):
                print(f"   Feature names: {booster.feature_names}")
        
        print(f"   Model was trained on {n_features} features")
    else:
        print("   Model file not found")
except Exception as e:
    print(f"   ERROR loading model: {e}")

# 5. Test actual prediction to see what happens
print(f"\n5. TESTING PREDICTION:")
try:
    model = joblib.load(Path("models/lgbm_model.joblib"))
    fs_df = store.load_features()
    
    if fs_df is not None and len(fs_df) > 0:
        # Get one row
        test_row = fs_df.head(1)
        test_row_cols = test_row.columns
        print(f"   Test row columns: {len(test_row_cols)}")
        
        # Select required features  
        available_cols = [f for f in feature_cols if f in test_row_cols]
        print(f"   Can select {len(available_cols)} of {len(feature_cols)} required features")
        
        X_test = test_row.select(available_cols).to_pandas()
        print(f"   X_test shape: {X_test.shape}")
        
        # Try prediction with shape check disabled
        try:
            pred = model.predict(X_test, predict_disable_shape_check=True)
            print(f"   Prediction WITH disable_shape_check=True: SUCCESS ({pred})")
        except Exception as e:
            print(f"   Prediction WITH disable_shape_check=True: FAILED ({e})")
        
        # Try prediction with shape check enabled
        try:
            pred = model.predict(X_test)
            print(f"   Prediction WITH normal shape check: SUCCESS ({pred})")
        except Exception as e:
            print(f"   Prediction WITH normal shape check: FAILED ({e})")
except Exception as e:
    print(f"   ERROR during test: {e}")

print("\n" + "=" * 70)
print("DIAGNOSIS COMPLETE")
print("=" * 70)
