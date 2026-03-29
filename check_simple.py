#!/usr/bin/env python3
"""Check M5 data coverage."""
import polars as pl
from pathlib import Path

data_dir = Path("d:/Sem-8/DP/DP2/m5-forecasting-accuracy/data/raw")

# Check M5 structure
sales_train = pl.read_csv(data_dir / "sales_train_validation.csv")
print(f"Sales Train Validation shape: {sales_train.shape}")

# Unique items and stores
n_items = sales_train['item_id'].n_unique()
n_stores = sales_train['store_id'].n_unique()
n_combos = sales_train[['item_id', 'store_id']].unique().shape[0]

print(f"Unique items: {n_items}")
print(f"Unique stores: {n_stores}")
print(f"Unique item-store combos: {n_combos}")

# Show sample stores
stores = sales_train.select("store_id").unique().sort(by="store_id")["store_id"].to_list()
print(f"Stores: {stores}")
