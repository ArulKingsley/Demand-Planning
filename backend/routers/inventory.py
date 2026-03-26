"""Inventory alert endpoint router."""

from __future__ import annotations

from datetime import datetime
from fastapi import APIRouter, Request

import polars as pl
from backend.runtime import ensure_master_df
from backend.schemas import InventoryAlert, InventoryAlertsResponse


router = APIRouter(prefix="/inventory", tags=["inventory"])


@router.get("/alerts", response_model=InventoryAlertsResponse)
async def inventory_alerts(request: Request) -> InventoryAlertsResponse:
    """Return stockout and overstock alerts based on expected demand."""
    master = ensure_master_df(request)
    if master is None:
        return InventoryAlertsResponse(alerts=[])

    df_valid = master.filter(pl.col("units_sold").is_not_null()).sort(["item_id", "store_id", "date"])
    
    grouped_pl = (
        df_valid.group_by(["item_id", "store_id", "cat_id", "dept_id"])
        .agg(
            expected_demand=pl.col("units_sold").tail(28).mean(),
            current_stock_7=pl.col("units_sold").tail(7).mean(),
            current_stock_28=pl.col("units_sold").tail(28).mean(),
            last_sale_date=pl.col("date").max().cast(pl.Utf8)
        )
        .fill_null(0.0)
    )
    grouped = grouped_pl.to_pandas()

    alerts: list[InventoryAlert] = []
    for _, row in grouped.iterrows():
        expected = float(row["expected_demand"])
        # Use 7-day stock, but fall back to 28-day if 7-day is zero
        stock = float(row["current_stock_7"])
        if stock == 0.0:
            stock = float(row["current_stock_28"])
        
        if stock < expected * 0.5:
            severity = min(expected / (stock + 0.01), 1.0)
            alerts.append(
                InventoryAlert(
                    item_id=str(row["item_id"]),
                    store_id=str(row["store_id"]),
                    current_stock=stock,
                    expected_demand=expected,
                    risk_type="stockout",
                    severity=float(severity),
                    last_sale_date=str(row["last_sale_date"]),
                    category=str(row["cat_id"]),
                    department=str(row["dept_id"])
                )
            )
        elif stock > expected * 2.5:
            severity = min(stock / (expected + 0.01) / 2.5, 1.0)
            alerts.append(
                InventoryAlert(
                    item_id=str(row["item_id"]),
                    store_id=str(row["store_id"]),
                    current_stock=stock,
                    expected_demand=expected,
                    risk_type="overstock",
                    severity=float(severity),
                    last_sale_date=str(row["last_sale_date"]),
                    category=str(row["cat_id"]),
                    department=str(row["dept_id"])
                )
            )

    alerts = sorted(alerts, key=lambda item: item.severity, reverse=True)
    return InventoryAlertsResponse(
        alerts=alerts[:200],
        total_stockout_risk=len([a for a in alerts if a.risk_type == "stockout"]),
        total_overstock_risk=len([a for a in alerts if a.risk_type == "overstock"]),
        generated_at=datetime.now().isoformat()
    )
