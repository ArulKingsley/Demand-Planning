import os
import sys
import polars as pl
from dotenv import load_dotenv
from pathlib import Path

# Add current dir to path
sys.path.append(os.getcwd())

load_dotenv()

from src.data_loader import load_m5
from src.feature_engineer import engineer_features

data_dir = os.getenv("M5_DATA_DIR")
print(f"Loading from: {data_dir}")

df = load_m5(data_dir)
print(f"Total rows: {len(df)}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")

feat_df = engineer_features(df)
print(f"Featured rows: {len(feat_df)}")
print(f"Featured Date range: {feat_df['date'].min()} to {feat_df['date'].max()}")

null_targets = feat_df.filter(pl.col("target").is_null())
print(f"Null target rows: {len(null_targets)}")
if len(null_targets) > 0:
    print(f"Null target date range: {null_targets['date'].min()} to {null_targets['date'].max()}")

valid_targets = feat_df.filter(pl.col("target").is_not_null())
print(f"Non-null target rows: {len(valid_targets)}")
if len(valid_targets) > 0:
    print(f"Non-null target date range: {valid_targets['date'].min()} to {valid_targets['date'].max()}")
