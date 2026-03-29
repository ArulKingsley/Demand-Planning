"""Deterministic representative sampling for large M5 training pipelines."""

from __future__ import annotations

import polars as pl


def coverage_counts(df: pl.DataFrame) -> dict[str, int]:
    """Return core coverage metrics used in build/retrain reporting."""
    pair_df = df.select(["item_id", "store_id"]).unique()
    return {
        "rows": int(df.height),
        "unique_pairs": int(pair_df.height),
        "unique_items": int(df.select("item_id").n_unique()),
        "unique_stores": int(df.select("store_id").n_unique()),
    }


def sample_representative_rows(
    df: pl.DataFrame,
    max_rows_per_pair: int = 365,
    sort_by_date: bool = True,
) -> pl.DataFrame:
    """Cap rows per item-store pair while preserving all pairs at least once.

    The latest rows are retained to keep training focused on recent behavior.
    """
    if df.is_empty():
        return df

    frame = df.sort(["item_id", "store_id", "date"]) if sort_by_date and "date" in df.columns else df
    
    # Compute minimum row number to keep per pair (keep last max_rows_per_pair)
    sampled = (
        frame.with_row_count("_rn")
        .with_columns(
            pl.len().over(["item_id", "store_id"]).alias("_cnt"),
        )
        .with_columns(
            pl.when(pl.col("_cnt") > max_rows_per_pair)
            .then(pl.col("_cnt") - max_rows_per_pair)
            .otherwise(0)
            .alias("_threshold")
        )
        .filter(pl.col("_rn") >= pl.col("_threshold"))
        .drop(["_rn", "_cnt", "_threshold"])
    )
    return sampled
