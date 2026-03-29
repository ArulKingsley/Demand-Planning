#!/usr/bin/env python3
"""Check what features the trained model expects."""
import joblib
import json
from pathlib import Path

m = joblib.load('models/lgbm_model.joblib')
print(f'Model n_features_in_: {m.n_features_in_}')
print(f'Model booster num_feature: {m.booster_.num_feature()}')

# Check feature_columns.json
fc_path = Path('models/feature_columns.json')
if fc_path.exists():
    with open(fc_path) as f:
        feature_cols = json.load(f)
    print(f'feature_columns.json count: {len(feature_cols)}')
    print(f'Features list: {feature_cols}')
else:
    print("feature_columns.json not found")
