"""Offline/Online Feature Store for pre-computed demand features."""
import os
import polars as pl
from typing import Any

class FeatureStore:
    def __init__(self, store_dir: str = "data/feature_store"):
        """Initialize Feature Store with storage path."""
        self.store_dir = store_dir
        os.makedirs(self.store_dir, exist_ok=True)
        self.offline_features_path = os.path.join(self.store_dir, "historical_features.parquet")
        
    def save_features(self, df: pl.DataFrame):
        """Materialize massive feature dataframe to parquet for low-latency loading."""
        df.write_parquet(self.offline_features_path)
        
    def load_features(self) -> pl.DataFrame | None:
        """Load materialized features into memory (used during backend startup)."""
        if os.path.exists(self.offline_features_path):
            return pl.read_parquet(self.offline_features_path)
        return None
