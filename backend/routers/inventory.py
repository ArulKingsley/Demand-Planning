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
            std_demand=pl.col("units_sold").tail(28).std(),
            current_stock_7=pl.col("units_sold").tail(7).mean(),
            current_stock_28=pl.col("units_sold").tail(28).mean(),
            last_sale_date=pl.col("date").max().cast(pl.Utf8)
        )
        .fill_null(0.0)
    )
    grouped = grouped_pl.to_pandas()

    LEAD_TIME = 7
    Z_SCORE = 1.65 # 95% service level

    alerts: list[InventoryAlert] = []
    for _, row in grouped.iterrows():
        expected = float(row["expected_demand"])
        std_dev = float(row["std_demand"])
        stock = float(row["current_stock_7"])
        if stock == 0.0:
            stock = float(row["current_stock_28"])
        
        # Optimization Math
        import math
        safety_stock = Z_SCORE * std_dev * math.sqrt(LEAD_TIME)
        reorder_point = (expected * LEAD_TIME) + safety_stock
        
        days_remaining = int(stock / (expected + 0.01))
        recommended_qty = max(0, math.ceil(reorder_point * 1.5 - stock))

        risk_type = "healthy"
        severity = 0.0
        
        if stock < reorder_point:
            risk_type = "stockout"
            severity = min((reorder_point - stock) / (reorder_point + 0.01), 1.0)
        elif stock > reorder_point * 4:
            risk_type = "overstock"
            severity = min((stock - reorder_point * 4) / (stock + 0.01), 1.0)

        alerts.append(
            InventoryAlert(
                item_id=str(row["item_id"]),
                store_id=str(row["store_id"]),
                current_stock=stock,
                expected_demand=expected,
                risk_type=risk_type, # Now includes stockout/overstock/healthy
                severity=float(severity),
                last_sale_date=str(row["last_sale_date"]),
                category=str(row["cat_id"]),
                department=str(row["dept_id"]),
                reorder_point=float(reorder_point),
                safety_stock=float(safety_stock),
                recommended_order_quantity=float(recommended_qty),
                days_of_stock_remaining=days_remaining
            )
        )

    alerts = sorted(alerts, key=lambda item: item.severity, reverse=True)
    return InventoryAlertsResponse(
        alerts=alerts[:200],
        total_stockout_risk=len([a for a in alerts if a.risk_type == "stockout"]),
        total_overstock_risk=len([a for a in alerts if a.risk_type == "overstock"]),
        generated_at=datetime.now().isoformat()
    )
