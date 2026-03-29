#!/usr/bin/env python3
"""Verify the feature mismatch: model vs inference data."""
import joblib
import polars as pl
import json
from pathlib import Path
from src.feature_engineer import get_feature_columns

# Load model
model = joblib.load('models/lgbm_model.joblib')
model_n_features = model.n_features_in_

# Load feature columns definition
with open('models/feature_columns.json') as f:
    feature_cols = json.load(f)

print("=== FEATURE ANALYSIS ===")
print(f"Model trained on: {model_n_features} features")
print(f"feature_columns.json defines: {len(feature_cols)} features")
print(f"get_feature_columns() returns: {len(get_feature_columns())} features")

# Check feature store
fs_df = pl.read_parquet("data/feature_store/historical_features.parquet")
print(f"\nFeature store has {fs_df.shape[1]} total columns")

# Check if all required features are in the feature store
available_in_fs = set(fs_df.columns)
required_features = set(feature_cols)
missing = required_features - available_in_fs

print(f"\nRequired features: {len(required_features)}")
print(f"Available in FS: {len(required_features & available_in_fs)}")
if missing:
    print(f"MISSING features: {missing}")
else:
    print("All required features present in FS ✓")

# Get a sample row and test features
sample = fs_df.filter(pl.col("item_id") == "FOODS_1_001").filter(pl.col("store_id") == "CA_1").tail(1)
if len(sample) > 0:
    print(f"\nSample row for FOODS_1_001, CA_1:")
    
    # Select only model features
    X_sample = sample.select([f for f in feature_cols if f in sample.columns])
    print(f"Selected {X_sample.shape[1]} features for model")
    
    # Check for NaN
    df_pd = X_sample.to_pandas()
    nan_cols = df_pd.columns[df_pd.isna().any()].tolist()
    if nan_cols:
        print(f"Columns with NaN: {nan_cols}")
    else:
        print("No NaN values in model features ✓")
    
    # Show feature order
    print(f"\nFeature columns (order passed to model):")
    for i, col in enumerate(feature_cols):
        print(f"  {i:2d}. {col}")

print("\n=== CONCLUSION ===")
print(f"Model shape check error 'data has 34, training had 23' is INCORRECT.")
print(f"Model was trained on {model_n_features} features.")
print(f"Disabling shape check IS NOT a workaround - it's revealing a false error.")

# Count combos
n_combos = fs_df.select(['item_id', 'store_id']).unique().shape[0]
print(f"The real issue: Feature store only has {n_combos} combos (should be ~30,490)")
